#!/usr/bin/env python3
"""Guarded, resumable 8B adapter pilot, feature caching, training and evaluation."""
import fcntl
import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from resume_work import GPU_UUID, LOGS, SDP, gpu_readings
from test_sama_videos import save_json

HERE = Path(__file__).resolve().parent
ROOT = SDP / 'SDP-sama/multiturn_8b'
PYTHON = str(SDP / '.envs/sama/bin/python')
ACTIVE = None


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def status(stage, **extra):
    save_json(LOGS / 'sama_8b_finetune_status.json', dict(stage=stage, updated_at=time.time(),
        model='SAMA-8B', controller_pid=os.getpid(), gpu_uuid=GPU_UUID, physical_gpu=1, power_limit_w=200,
        max_temperature_c=75, memory_limit_gib=14, worker=read(ROOT/'worker_progress.json'), **extra))


def fans_ready():
    fans = read(LOGS/'sama_8b_training_fans.json')
    return fans.get('gpu_uuid') == GPU_UUID and fans.get('mode') == 'full' and \
        time.time() - fans.get('updated_at', 0) < 20 and fans.get('fans') and all(f['target'] == 100 for f in fans['fans'])


def run(command, stage):
    global ACTIVE
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU_UUID, BNB_CUDA_VERSION='118',
        LD_LIBRARY_PATH='/usr/local/cuda-11.8/targets/x86_64-linux/lib', HF_HUB_OFFLINE='1',
        OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    env['SAMA_8B_GUARDED_CONTROLLER_PID']=str(os.getpid())
    with (LOGS/'sama_8b_finetune_worker.log').open('a') as log:
        ACTIVE = subprocess.Popen(['/usr/bin/nice', '-n', '19', *command], env=env, stdout=log, stderr=subprocess.STDOUT,start_new_session=True)
        try:
            while ACTIVE.poll() is None:
                reading = gpu_readings(200)
                if not fans_ready():
                    raise ValueError('GPU-1 fan target must remain at 100% during GPU work.')
                status(stage, gpu=reading)
                try:
                    ACTIVE.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
            if ACTIVE.returncode:
                raise ValueError(stage + ' failed. See logs/sama_8b_finetune_worker.log.')
        finally:
            if ACTIVE.poll() is None:
                try:os.killpg(ACTIVE.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:
                    ACTIVE.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:os.killpg(ACTIVE.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    ACTIVE.wait()
            ACTIVE = None


def main():
    global ROOT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnose',action='store_true')
    parser.add_argument('--v2-pilot',action='store_true')
    parser.add_argument('--v3',action='store_true')
    parser.add_argument('--v4',action='store_true')
    parser.add_argument('--v5',action='store_true')
    parser.add_argument('--v6',action='store_true')
    parser.add_argument('--v7',action='store_true')
    parser.add_argument('--v7-checkpoints',action='store_true')
    parser.add_argument('--detector-dialogue',action='store_true')
    parser.add_argument('--v6-runtime',action='store_true')
    parser.add_argument('--window-comparison',action='store_true')
    parser.add_argument('--v8-pilot',action='store_true')
    parser.add_argument('--v8',action='store_true')
    parser.add_argument('--v8-all',action='store_true')
    parser.add_argument('--region-probe',action='store_true')
    parser.add_argument('--region-full',action='store_true')
    args=parser.parse_args()
    if args.v8_all and any(value for key,value in vars(args).items() if key!='v8_all'):
        parser.error('Run the frozen all-example audit separately.')
    if args.v8 and any(value for key,value in vars(args).items() if key!='v8'):
        parser.error('Run the V8 coverage experiment separately.')
    if args.v8_pilot and any(value for key,value in vars(args).items() if key!='v8_pilot'):
        parser.error('Run the V8 memory pilot separately.')
    if args.window_comparison and any(value for key,value in vars(args).items() if key!='window_comparison'):
        parser.error('Run the frozen-model window comparison separately.')
    if args.v6_runtime and any([args.v2_pilot,args.v3,args.v4,args.v5,args.v6,args.v7,args.v7_checkpoints,args.detector_dialogue,args.region_probe,args.region_full,args.diagnose]):
        parser.error('Run V6 runtime validation separately.')
    if args.detector_dialogue and any([args.v2_pilot,args.v3,args.v4,args.v5,args.v6,args.v7,args.v7_checkpoints,args.region_probe,args.region_full,args.diagnose]):
        parser.error('Run the detector-guided dialogue comparison separately.')
    if args.v7_checkpoints and any([args.v2_pilot,args.v3,args.v4,args.v5,args.v6,args.v7,args.region_probe,args.region_full,args.diagnose]):
        parser.error('Run the earlier-checkpoint comparison separately.')
    if args.v7 and any([args.v2_pilot,args.v3,args.v4,args.v5,args.v6,args.region_probe,args.region_full,args.diagnose]):
        parser.error('Run the V7 repair experiment separately.')
    if args.v6 and any([args.v2_pilot,args.v3,args.v4,args.v5,args.region_probe,args.region_full,args.diagnose]):
        parser.error('Run the V6 pilot as a separate experiment.')
    if args.v5 and any([args.v2_pilot,args.v3,args.v4,args.region_probe,args.region_full,args.diagnose]):
        parser.error('Run the V5 pilot as a separate experiment.')
    if args.v2_pilot:
        ROOT=SDP/'SDP-sama/multiturn_8b_v2'
    if args.v3:
        ROOT=SDP/'SDP-sama/multiturn_8b_v3'
    if args.v4:
        ROOT=SDP/'SDP-sama/multiturn_8b_v4'
    if args.v5:
        ROOT=SDP/'SDP-sama/multiturn_8b_v5'
        from finetune_8b_v5 import preflight
        preflight(ROOT)  # Empty or unverified data must fail before waiting for fans.
    if args.v6:
        ROOT=SDP/'SDP-sama/multiturn_8b_v6'
        from prepare_8b_v6 import preflight
        preflight(ROOT)
    if args.v7:
        ROOT=SDP/'SDP-sama/multiturn_8b_v7'
        from prepare_8b_v7 import preflight
        preflight(ROOT)
    if args.v7_checkpoints:
        ROOT=SDP/'SDP-sama/multiturn_8b_v7/checkpoint_audit'
        from evaluate_8b_v7_checkpoints import preflight
        preflight(ROOT)
    if args.detector_dialogue:
        ROOT=SDP/'SDP-sama/detector_guided_dialogue_v1'
        from evaluate_detector_guided_dialogue import preflight
        preflight(ROOT)
    if args.v6_runtime:
        ROOT=SDP/'SDP-sama/multiturn_8b_v6'
        from prepare_8b_v6 import preflight
        preflight(ROOT)
    if args.region_probe or args.region_full:
        ROOT=SDP/('SDP-sama/region_probe_8b_full' if args.region_full else 'SDP-sama/region_probe_8b')
    if args.window_comparison:
        ROOT=SDP/'SDP-sama/windowed_8b_v1'
        from evaluate_windowed_8b import preflight
        preflight(ROOT)
    if args.v8_pilot:
        ROOT=SDP/'SDP-sama/multiturn_8b_v8'
        from pilot_8b_v8 import preflight
        preflight(ROOT)
    if args.v8:
        ROOT=SDP/'SDP-sama/multiturn_8b_v8'
        from finetune_8b_v8 import preflight
        preflight(ROOT)
    if args.v8_all:
        ROOT=SDP/'SDP-sama/all_examples_8b_v8'
        from evaluate_all_8b_v8 import preflight
        preflight(ROOT)
    with (LOGS/'.8b_finetuning.lock').open('a') as once:
        fcntl.flock(once, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.v8_all and read(ROOT/'results.json').get('technical_checks_passed'):
            status('All-example frozen V6/V8 audit complete',metrics=read(ROOT/'results.json').get('metrics'))
            return
        if args.v8 and read(ROOT/'evaluation.json').get('technical_checks_passed'):
            status('V8 training and development comparison complete',development_gate_passed=read(ROOT/'evaluation.json').get('development_gate_passed'))
            return
        if args.v8_pilot and read(ROOT/'pilot_result.json').get('passed'):
            status('V8 bounded memory pilot complete; full training not started',results=read(ROOT/'pilot_result.json'))
            return
        if args.window_comparison and read(ROOT/'results.json').get('technical_checks_passed'):
            status('Frozen-model window comparison complete',metrics=read(ROOT/'results.json').get('metrics'))
            return
        if args.v6_runtime and read(ROOT/'runtime_smoke.json').get('passed'):
            status('V6 real-worker runtime validation complete',results=read(ROOT/'runtime_smoke.json'))
            return
        if args.detector_dialogue and read(ROOT/'results.json').get('technical_checks_passed'):
            status('Matched detector-guided dialogue comparison complete',results=read(ROOT/'results.json'))
            return
        if args.v7_checkpoints and read(ROOT/'results.json').get('technical_checks_passed'):
            status('Earlier V7 checkpoint comparison complete',results=read(ROOT/'results.json'))
            return
        if args.v7 and read(ROOT/'evaluation.json').get('technical_checks_passed'):
            status('V7 comparison complete; review false alarms and event recall',evaluation=read(ROOT/'evaluation.json'))
            return
        if args.v6 and read(ROOT/'evaluation.json').get('technical_checks_passed'):
            status('V6 pilot complete; review validation results',evaluation=read(ROOT/'evaluation.json'))
            return
        if args.v5 and read(ROOT/'train_result.json').get('passed'):
            status('V5 research training complete; manual evaluation required',results=read(ROOT/'train_result.json'))
            return
        if (args.region_probe or args.region_full) and read(ROOT/'results.json').get('passed'):
            status('Complete',diagnostic=read(ROOT/'results.json'))
            return
        if args.v3 and read(ROOT/'train_result.json').get('passed') and read(ROOT/'evaluation.json').get('technical_checks_passed') and read(ROOT/'runtime_smoke.json').get('passed'):
            status('Complete',results=read(ROOT/'train_result.json'),evaluation=read(ROOT/'evaluation.json'),runtime_smoke=read(ROOT/'runtime_smoke.json'))
            return
        if args.v4 and read(ROOT/'train_result.json').get('passed') and read(ROOT/'evaluation.json').get('technical_checks_passed') and (not read(ROOT/'adapter_release.json') or read(ROOT/'runtime_smoke.json').get('passed')):
            status('Complete',results=read(ROOT/'train_result.json'),evaluation=read(ROOT/'evaluation.json'))
            return
        while not fans_ready():
            status('Waiting for GPU 1 fans at 100%')
            time.sleep(2)
        with (LOGS/'.pipeline.lock').open('a') as lock:
            status('Waiting for GPU 1')
            fcntl.flock(lock, fcntl.LOCK_EX)
            if args.v8_all:
                for stage in ['cache','generate','score']:
                    if stage!='score' and read(ROOT/(stage+'_result.json')).get('passed'):continue
                    run([PYTHON,'-u',str(HERE/'evaluate_all_8b_v8.py'),'--stage',stage],
                        'All-example frozen V6/V8 audit: '+stage)
                status('All-example frozen V6/V8 audit complete',metrics=read(ROOT/'results.json').get('metrics'))
                return
            if args.v8:
                for stage in ['cache','train','evaluate']:
                    marker='evaluation.json' if stage=='evaluate' else stage+'_result.json'
                    value=read(ROOT/marker)
                    if value.get('passed') or (stage=='evaluate' and value.get('technical_checks_passed')):continue
                    run([PYTHON,'-u',str(HERE/'finetune_8b_v8.py'),'--stage',stage],
                        {'cache':'Completing V8 question features','train':'Training source-covered V8 category dialogue','evaluate':'Comparing V8 with base and V6'}[stage])
                status('V8 training and development comparison complete',development_gate_passed=read(ROOT/'evaluation.json').get('development_gate_passed'))
                return
            if args.v8_pilot:
                if not read(ROOT/'pilot_cache_result.json').get('passed'):
                    run([PYTHON,'-u',str(HERE/'pilot_8b_v8.py'),'--stage','cache'],'Preparing eight V8 pilot question features')
                run([PYTHON,'-u',str(HERE/'pilot_8b_v8.py'),'--stage','pilot'],'Testing four bounded V8 optimizer updates')
                status('V8 bounded memory pilot complete; full training not started',results=read(ROOT/'pilot_result.json'))
                return
            if args.window_comparison:
                for stage in ['cache','generate','score']:
                    if stage!='score' and read(ROOT/(stage+'_result.json')).get('passed'):continue
                    run([PYTHON,'-u',str(HERE/'evaluate_windowed_8b.py'),'--stage',stage],
                        'Frozen-model window comparison: '+stage)
                status('Frozen-model window comparison complete',metrics=read(ROOT/'results.json').get('metrics'))
                return
            if args.v6_runtime:
                run([PYTHON,'-u',str(HERE/'smoke_8b_v6_runtime.py')],'Validating V6 chat and native masks in SHAHEEN')
                status('V6 real-worker runtime validation complete',results=read(ROOT/'runtime_smoke.json'))
                return
            if args.detector_dialogue:
                run([PYTHON,'-u',str(HERE/'evaluate_detector_guided_dialogue.py')],'Comparing fresh V6 dialogue with and without model estimates')
                status('Matched detector-guided dialogue comparison complete',results=read(ROOT/'results.json'))
                return
            if args.v7_checkpoints:
                run([PYTHON,'-u',str(HERE/'evaluate_8b_v7_checkpoints.py')],'Comparing earlier V7 checkpoints; inference only')
                status('Earlier V7 checkpoint comparison complete',results=read(ROOT/'results.json'))
                return
            if args.v7:
                for stage,label in [('rollouts','Generating V6 histories from training clips'),('pilot','Checking V7 repair training memory'),
                                    ('train','Training balanced V7 false-alarm repair'),('evaluate','Comparing V7 with V6')]:
                    marker='evaluation.json' if stage=='evaluate' else stage+'_result.json'
                    result=read(ROOT/marker)
                    if result.get('passed') or (stage=='evaluate' and result.get('technical_checks_passed')):
                        continue
                    run([PYTHON,'-u',str(HERE/'finetune_8b_v7.py'),'--stage',stage],label)
                status('V7 comparison complete; review false alarms and event recall',results=read(ROOT/'train_result.json'),evaluation=read(ROOT/'evaluation.json'))
                return
            if args.v6:
                for stage,label in [('cache','Preparing V6 timing features'),('pilot','Testing V6 forward/backward memory'),
                                    ('train','Fine-tuning the bounded V6 8B pilot'),('evaluate','Comparing V6 with base 8B on validation videos')]:
                    marker='evaluation.json' if stage=='evaluate' else stage+'_result.json'
                    result=read(ROOT/marker)
                    if result.get('passed') or (stage=='evaluate' and result.get('technical_checks_passed')):
                        continue
                    run([PYTHON,'-u',str(HERE/'finetune_8b_v6.py'),'--stage',stage],label)
                status('V6 pilot complete; review validation results',results=read(ROOT/'train_result.json'),evaluation=read(ROOT/'evaluation.json'))
                return
            if args.v5:
                if not read(ROOT/'cache_result.json').get('passed'):
                    run([PYTHON,'-u',str(HERE/'finetune_8b_v5.py'),'--stage','cache'],'Caching reviewed V5 visual features')
                run([PYTHON,'-u',str(HERE/'finetune_8b_v5.py'),'--stage','train'],'Training the reviewed SAMA-8B V5 research pilot')
                status('V5 research training complete; manual evaluation required',results=read(ROOT/'train_result.json'))
                return
            if args.v4:
                if not read(ROOT/'train_result.json').get('passed'):
                    run([PYTHON,'-u',str(HERE/'finetune_8b_v4.py'),'--stage','train'],'Training the provisional SAMA-8B v4 experiment')
                if not read(ROOT/'evaluation.json').get('technical_checks_passed'):
                    run([PYTHON,'-u',str(HERE/'evaluate_8b_v4.py')],'Comparing base/v3/v4 on development validation')
                if read(ROOT/'adapter_release.json') and not read(ROOT/'runtime_smoke.json').get('passed'):
                    run([PYTHON,'-u',str(HERE/'smoke_8b_v4_runtime.py')],'Checking v4 through the real SHAHEEN worker')
                status('Complete',results=read(ROOT/'train_result.json'),evaluation=read(ROOT/'evaluation.json'))
                return
            if args.region_probe or args.region_full:
                extra=['--full-training'] if args.region_full else []
                if not read(ROOT/'cache_result.json').get('passed'):
                    run([PYTHON,'-u',str(HERE/'region_probe_8b.py'),'--stage','cache',*extra],'Extracting annotation-assisted vehicle-crop features')
                run([PYTHON,'-u',str(HERE/'region_probe_8b.py'),'--stage','score',*extra],'Comparing whole-frame and annotation-assisted vehicle features')
                status('Complete',diagnostic=read(ROOT/'results.json'))
                return
            if args.v3:
                if not read(ROOT/'train_result.json').get('passed'):
                    run([PYTHON,'-u',str(HERE/'finetune_8b_v3.py')],'Training the source-covering SAMA-8B experiment')
                if not (ROOT/'evaluation.json').exists():
                    run([PYTHON,'-u',str(HERE/'evaluate_8b_v3.py')],'Testing the selected 8B adapter on fresh videos')
                if not read(ROOT/'runtime_smoke.json').get('passed'):
                    run([PYTHON,'-u',str(HERE/'smoke_8b_adapter_runtime.py')],'Checking the adapter with SHAHEEN descriptions and native masks')
                status('Complete',results=read(ROOT/'train_result.json'),evaluation=read(ROOT/'evaluation.json'),runtime_smoke=read(ROOT/'runtime_smoke.json'))
                return
            if args.v2_pilot:
                run([PYTHON,'-u',str(HERE/'finetune_8b_v2_pilot.py')],'Testing improved 8B grounding objective')
                status('Complete',pilot=read(ROOT/'pilot_result.json'))
                return
            if args.diagnose:
                run([PYTHON,'-u',str(HERE/'diagnose_8b_grounding.py')],'Diagnosing 8B visual grounding')
                status('Complete',diagnostic=read(ROOT/'diagnostics_v1/summary.json'))
                return
            for stage, label in [('pilot','Testing 8B forward/backward memory'),('cache','Preparing frozen visual features'),('train','Fine-tuning SAMA-8B adapters')]:
                marker = ROOT/(stage+'_result.json')
                if read(marker).get('passed'):
                    continue
                run([PYTHON,'-u',str(HERE/'finetune_sama_8b.py'),'--stage',stage],label)
            run([PYTHON,'-u',str(HERE/'evaluate_8b_adapter.py')],'Evaluating held-out conversations')
            status('Complete', results=read(ROOT/'train_result.json'), evaluation=read(ROOT/'evaluation.json'))


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        main()
    except BaseException as exc:
        status('Stopped; attention required', error=str(exc))
        raise
