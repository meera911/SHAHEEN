#!/usr/bin/env python3
"""Start the local UI and optional 8B batch outside the browser's process group."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

SDP = Path(__file__).resolve().parents[3]


def ensure_runtime_cooling():
    unit='shaheen-gpu1-runtime-fans.service'
    if subprocess.run(['systemctl','is-active','--quiet',unit]).returncode==0:return True
    command=['systemd-run','--unit=shaheen-gpu1-runtime-fans','--collect',
        '/usr/bin/python3',str(SDP/'SAMA/scripts/sdp/gpu1_training_fans.py'),'--runtime']
    result=subprocess.run(['sudo','-n',*command],capture_output=True,text=True)
    if result.returncode and sys.stdin.isatty():
        print('Administrator access is needed for GPU 1 fan control. No GPU model starts during setup.')
        result=subprocess.run(['sudo',*command])
    if result.returncode:
        print('GPU cooling setup was not completed. Annotation lookup stays available; GPU jobs require the cooling helper.')
        print('Run ./cctvgpt/run.sh from a terminal to enable it.')
        return False
    return True


def start(unit, environment, script, log, pidfile, arguments=()):
    active = subprocess.run(['systemctl', '--user', 'is-active', unit], capture_output=True, text=True)
    if active.stdout.strip() != 'active':
        subprocess.run(['systemctl', '--user', 'reset-failed', unit], capture_output=True)
        command = ['systemd-run', '--user', '--unit=' + unit,
            '--property=MemoryHigh=10G', '--property=MemoryMax=14G', '--property=MemorySwapMax=0',
            '--property=CPUQuota=200%', '--property=Nice=19', '--property=IOWeight=10',
            '--property=OOMScoreAdjust=500', '--property=KillMode=control-group',
            '--property=OOMPolicy=' + ('continue' if 'cctvgpt' in unit else 'stop'),
            '--property=TimeoutStopSec=20', '--working-directory=' + str(SDP / 'SAMA'),
            '--property=StandardOutput=append:' + str(SDP / 'logs' / log), '--property=StandardError=inherit',
            '--setenv=OMP_NUM_THREADS=2', '--setenv=MKL_NUM_THREADS=2', '--setenv=OPENBLAS_NUM_THREADS=1']
        for key in ['CCTVGPT_DATA_DIR', 'CCTVGPT_IMPORT_MODELS']:
            if key in os.environ:
                command.append('--setenv=' + key + '=' + os.environ[key])
        command += [str(SDP / '.envs' / environment / 'bin/python'), '-u', str(SDP / 'SAMA' / script), *arguments]
        subprocess.run(command, check=True)
    pid = subprocess.check_output(['systemctl', '--user', 'show', unit, '--property=MainPID', '--value'], text=True).strip()
    (SDP / 'logs' / pidfile).write_text(pid)
    print(unit + ': running, PID ' + pid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8787)
    parser.add_argument('--batch', action='store_true', help='Also resume the 8B validation and all-video batch')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('Choose a valid local port')
    suffix = '' if args.port == 8787 else '-' + str(args.port)
    start('sdp-cctvgpt' + suffix, 'cctvgpt', 'cctvgpt/app.py', 'cctvgpt_server' + suffix + '.log',
        'cctvgpt_server' + suffix + '.pid', ['--port', str(args.port)])
    ensure_runtime_cooling()
    if args.batch:
        start('sdp-sama-8b', 'sama', 'scripts/sdp/run_sama_8b_pipeline.py', 'sama_8b_controller.log', 'sama_8b_pipeline.pid')
    print('Open http://127.0.0.1:' + str(args.port))


if __name__ == '__main__':
    main()
