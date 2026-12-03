#!/usr/bin/env python3
"""Run a bounded CPU batch or an explicitly requested, power-capped GPU test."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SDP = Path(__file__).resolve().parents[3]
LOGS = SDP / 'logs'
GPU_UUID = 'GPU-9ba92468-f5ae-abef-6a6a-603681f67102'


def gpu_readings(maximum_watts=100):
    output = subprocess.check_output(['nvidia-smi', '-i', GPU_UUID,
        '--query-gpu=power.limit,temperature.gpu,power.draw,memory.used',
        '--format=csv,noheader,nounits'], text=True, timeout=5)
    limit, temperature, watts, memory = map(float, output.strip().split(','))
    if limit > maximum_watts or temperature >= 75:
        raise RuntimeError(f'GPU test stopped: power limit={limit} W, temperature={temperature} C')
    return dict(power_limit_w=limit, temperature_c=temperature, power_w=watts, memory_mb=memory)


def status(**data):
    data['updated_at'] = time.time()
    path = LOGS / 'pipeline_status.json'
    temp = path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--gpu-test', action='store_true')
    modes.add_argument('--gpu-run', action='store_true', help='Finish the remaining masks using the monitored GPU settings')
    parser.add_argument('--gpu-frames', type=int, choices=[10, 100], default=10)
    parser.add_argument('--fast', action='store_true', help='Use one-second GPU pauses after the FP16 benchmark')
    parser.add_argument('--pause-seconds', type=float, help='Override the pause between frames')
    parser.add_argument('--threads', type=int, choices=[1, 2], default=1)
    parser.add_argument('--box-batch-size', type=int, choices=[1, 2, 4], default=1)
    parser.add_argument('--frame-batch-size', type=int, choices=[1, 2, 4], default=1)
    parser.add_argument('--instance-only', action='store_true')
    parser.add_argument('--power-limit-w', type=int, choices=[100, 125, 200], default=100)
    args = parser.parse_args()
    with (LOGS / '.pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpu_enabled = args.gpu_test or args.gpu_run
        if args.fast and not gpu_enabled:
            parser.error('--fast requires --gpu-test or --gpu-run')
        readings = gpu_readings(args.power_limit_w) if gpu_enabled else None
        device, precision, budget, pause = ('cuda', 'fp16', args.gpu_frames, 5) if gpu_enabled else ('cpu', 'fp32', 3, 3)
        if args.fast:
            pause = 1
        if args.pause_seconds is not None:
            if args.pause_seconds < 0:
                parser.error('--pause-seconds must be nonnegative')
            pause = args.pause_seconds
        if args.gpu_run:
            budget = None
        environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': GPU_UUID if gpu_enabled else '', 'OMP_NUM_THREADS': str(args.threads),
                       'MKL_NUM_THREADS': str(args.threads), 'OPENBLAS_NUM_THREADS': '1',
                       'HF_HUB_OFFLINE': '1'}
        command = ['/usr/bin/nice', '-n', '19', '/home/basit/anaconda3/envs/sdp-sam3/bin/python',
            '-u', str(SDP / 'SAMA/scripts/sdp/generate_masks.py'), '--inventory',
            str(SDP / 'reports/mask_run_inventory_2026-11-22.json'), '--device', device,
            '--precision', precision, '--threads', str(args.threads), '--box-batch-size', str(args.box_batch_size),
            '--pause-seconds', str(pause)]
        if budget is not None:
            command.extend(['--frame-budget', str(budget)])
        command.extend(['--frame-batch-size', str(args.frame_batch_size)])
        if args.instance_only:
            command.append('--instance-only')
        log_name = 'masks_gpu_run.log' if args.gpu_run else ('masks_gpu_pilot.log' if args.gpu_test else 'masks_light.log')
        with (LOGS / log_name).open('a') as stream:
            worker = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=environment)
        (LOGS / 'masks_light.pid').write_text(str(worker.pid) + '\n')
        settings = dict(device=device, cpu_threads=args.threads, box_batch_size=args.box_batch_size,
                        frame_batch_size=args.frame_batch_size, instance_only=args.instance_only,
                        new_frame_limit=budget, pause_seconds=pause,
                        gpu_work_enabled=gpu_enabled, downloads_enabled=False, sama_inference_enabled=False)
        if gpu_enabled:
            settings.update(physical_gpu=1, gpu_uuid=GPU_UUID, power_limit_w=readings['power_limit_w'])
        running_state = 'generating_masks' if args.gpu_run else 'light_batch_running'
        status(state=running_state, mask_workers=[worker.pid], **settings)
        monitor_error = None
        samples = []
        try:
            if gpu_enabled:
                while worker.poll() is None:
                    sample = dict(timestamp=time.time(), **gpu_readings(args.power_limit_w))
                    if args.gpu_run:
                        with (LOGS / 'gpu_run_telemetry.jsonl').open('a') as telemetry:
                            telemetry.write(json.dumps(sample) + '\n')
                        progress_path = LOGS / 'masks_worker_0.json'
                        progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
                        if progress.get('pid') != worker.pid:
                            progress = {}
                        status(state=running_state, mask_workers=[worker.pid], gpu=sample,
                               progress=progress, **settings)
                    else:
                        samples.append(sample)
                        (LOGS / 'gpu_pilot_telemetry.json').write_text(json.dumps(samples, indent=2) + '\n')
                    try:
                        worker.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
            code = worker.wait()
        except Exception as exc:
            monitor_error = str(exc)
            worker.terminate()
            try:
                worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
            code = 1
        result = {}
        path = LOGS / 'masks_worker_0.json'
        if path.exists():
            result = json.loads(path.read_text())
            if result.get('pid') != worker.pid:
                result = {}
        next_step = 'Stopped after this small batch; assess PC responsiveness before increasing the workload.'
        if args.gpu_run and code == 0:
            status(state='checking_masks', **settings)
            for python, script in [('/home/basit/anaconda3/envs/sdp-sam3/bin/python', 'prepare_dataset.py'),
                                   (str(SDP / '.envs/sama/bin/python'), 'prepare_sama_inputs.py')]:
                with (LOGS / 'final_audit.log').open('a') as stream:
                    audit = subprocess.run(['/usr/bin/nice', '-n', '19', python,
                        str(SDP / 'SAMA/scripts/sdp' / script)], env=environment,
                        stdout=stream, stderr=subprocess.STDOUT)
                if audit.returncode:
                    code = audit.returncode
                    monitor_error = f'Final audit failed: {script}'
                    break
            next_step = 'Masks processed and input index refreshed; next is SAMA setup and inference.'
        complete_state = 'masks_complete' if args.gpu_run else 'light_batch_complete'
        status(state=complete_state if code == 0 else 'needs_attention',
               exit_code=code, result=result, monitor_error=monitor_error, **settings,
               next_step=next_step)
        return code


if __name__ == '__main__':
    sys.exit(main())
