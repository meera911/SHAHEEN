#!/usr/bin/env python3
"""Guarded launcher for SAMA-8B V9 GPU stages.

Rules (same as the SHAHEEN job runner): physical GPU 1 only; the shared logs/.pipeline.lock is held, so
SHAHEEN GPU jobs wait ("Waiting for GPU 1") instead of colliding; power cap <= 200 W; stop at 75 C;
the root GPU-1 fan service must report 100% within 15 s of GPU use (it returns to automatic when idle).

Usage: v9_controller.py STAGE [STAGE ...]
  STAGE = parity | features | train | runtime | eval=NAME[,NAME...]@dev|test     e.g. eval=v6,repair,v9@dev
"""
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import v9_common as v9
from resume_work import GPU_UUID, LOGS, gpu_readings

HERE = Path(__file__).resolve().parent
PYTHON = str(v9.SDP / '.envs/sama/bin/python')


def log(message):
    line = time.strftime('%Y-%m-%d %H:%M:%S ') + message
    print(line, flush=True)
    with (v9.OUT / 'controller.log').open('a') as stream:
        stream.write(line + '\n')


def cooling():
    try:
        value = json.loads((LOGS / 'shaheen_gpu1_runtime_fans.json').read_text())
    except (OSError, ValueError):
        return False, False
    ready = (value.get('gpu_uuid') == GPU_UUID and 0 <= time.time() - value.get('updated_at', 0) < 15
             and value.get('mode') in ('automatic', 'full') and bool(value.get('fans')))
    return ready, ready and value['mode'] == 'full' and all(f.get('target') == 100 for f in value['fans'])


MEMORY_PRESSURE = Path(f'/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/memory.pressure')


def memory_pressure():
    """'some avg10' memory pressure of the user manager: systemd-oomd kills a user app above 50% for 20 s."""
    for path in (MEMORY_PRESSURE, Path('/proc/pressure/memory')):
        try:
            return float(path.read_text().split()[1].split('=')[1])
        except (OSError, IndexError, ValueError):
            continue
    return 0.0


def release_feature_cache():
    """Drop the clean page cache of cached visual tokens, so a model load after training needs no heavy reclaim."""
    count = 0
    for directory in (v9.FEATURES, v9.V3_FEATURES):
        for path in directory.glob('*.pt'):
            try:
                fd = os.open(path, os.O_RDONLY)
            except OSError:
                continue
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                count += 1
            finally:
                os.close(fd)
    return count


def worker_args(stage):
    if stage == 'runtime':  # real SHAHEEN worker check of this run's adapter (v10_runtime_smoke.py)
        return []
    if stage in ('parity', 'features', 'smoke', 'train'):
        return [stage]
    if stage.startswith('eval=') and '@' in stage:
        names, split = stage[5:].split('@')
        return ['eval', names, split]
    raise SystemExit(__doc__)


def run(stage):
    arguments = worker_args(stage)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU_UUID, BNB_CUDA_VERSION='118',
               LD_LIBRARY_PATH='/usr/local/cuda-11.8/targets/x86_64-linux/lib', HF_HUB_OFFLINE='1',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', V9_CONTROLLER_PID=str(os.getpid()))
    log(f'START {stage} (run {v9.RUN}; page cache released for {release_feature_cache()} feature files)')
    with (v9.OUT / 'worker.log').open('a') as output:
        output.write(f'\n===== {time.strftime("%Y-%m-%d %H:%M:%S")} {stage}\n')
        output.flush()
        script = 'v10_runtime_smoke.py' if stage == 'runtime' else 'v9_worker.py'
        process = subprocess.Popen(['/usr/bin/nice', '-n', '19', PYTHON, '-u', str(HERE / script), *arguments],
                                   cwd=str(HERE), env=env, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
    gpu_since, last_change, seen, peak_temp, paused = None, time.monotonic(), None, 0, False
    progress = v9.OUT / 'progress.json'
    try:
        while process.poll() is None:
            reading = gpu_readings(200)  # raises when the cap exceeds 200 W or the GPU reaches 75 C
            peak_temp = max(peak_temp, reading['temperature_c'])
            ready, full = cooling()
            if not ready:
                raise RuntimeError('The GPU-1 fan service is not reporting.')
            if reading['memory_mb'] > 100:
                gpu_since = gpu_since or time.monotonic()
            else:
                gpu_since = None
            if gpu_since and time.monotonic() - gpu_since > 15 and not full:
                raise RuntimeError('GPU-1 fans are not at 100% while the GPU is in use.')
            pressure = memory_pressure()
            if pressure > 30 and not paused:
                os.killpg(process.pid, signal.SIGSTOP)
                paused = True
                log(f'Memory pressure {pressure:.0f}% (systemd-oomd acts at 50%): worker paused.')
            elif paused and pressure < 10:
                os.killpg(process.pid, signal.SIGCONT)
                paused = False
                log(f'Memory pressure {pressure:.0f}%: worker resumed.')
            stamp = progress.stat().st_mtime if progress.exists() else None
            if stamp != seen:
                seen, last_change = stamp, time.monotonic()
            if time.monotonic() - last_change > 1200:
                raise RuntimeError('No progress for 20 minutes.')
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        if process.returncode:
            raise RuntimeError(f'{stage} exited with code {process.returncode}; see {v9.OUT / "worker.log"}')
        log(f'DONE {stage} (peak {peak_temp:.0f} C)')
    finally:
        if process.poll() is None:
            log(f'STOPPING {stage}')
            try:
                os.killpg(process.pid, signal.SIGCONT)  # a paused worker cannot act on SIGTERM
            except ProcessLookupError:
                pass
            for sig, wait in ((signal.SIGTERM, 20), (signal.SIGKILL, 10)):
                try:
                    os.killpg(process.pid, sig)
                    process.wait(timeout=wait)
                    break
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    continue


def main():
    stages = sys.argv[1:]
    if not stages:
        raise SystemExit(__doc__)
    for stage in stages:
        worker_args(stage)
    if not (v9.OUT / 'design.json').exists():
        raise SystemExit('Run v9_prepare.py first.')
    with (LOGS / '.8b_finetuning.lock').open('a') as once, (LOGS / '.pipeline.lock').open('a') as pipeline:
        try:
            fcntl.flock(once, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('Another fine-tuning controller is running.')
        waiting = False
        while True:
            try:
                fcntl.flock(pipeline, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not waiting:
                    log('Waiting for GPU 1 (a SHAHEEN or other GPU job holds the pipeline lock).')
                    waiting = True
                time.sleep(5)
        gpu_readings(200)
        if not cooling()[0]:
            raise SystemExit('The GPU-1 fan service is not reporting; start SHAHEEN with cctvgpt/run.sh first.')
        try:
            for stage in stages:
                run(stage)
        except Exception as error:
            log(f'FAILED: {error}')
            raise SystemExit(1)
    log('All requested stages finished; GPU 1 released (fans return to automatic when idle).')


if __name__ == '__main__':
    main()
