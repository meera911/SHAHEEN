#!/usr/bin/env python3
"""Temporary privileged fan watcher for the single GPU-1 training service."""
import ctypes
import argparse
import json
import signal
import subprocess
import time
from pathlib import Path

GPU = b'GPU-9ba92468-f5ae-abef-6a6a-603681f67102'
ROOT = Path(__file__).resolve().parents[3]
GROUP = Path('/sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice/sdp-sama-8b-finetune.service')
UI_GROUP=Path('/sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice/sdp-cctvgpt.service')


def populated(group):
    try:return 'populated 1' in (group/'cgroup.events').read_text()
    except OSError:return False


def runtime_active():
    """Observe CUDA processes on GPU 1 only; idle desktop GPU 0 is untouched."""
    try:
        result=subprocess.run(['nvidia-smi','-i',GPU.decode(),'--query-compute-apps=pid','--format=csv,noheader,nounits'],
            capture_output=True,text=True,timeout=5)
    except (OSError,subprocess.TimeoutExpired):return True
    return bool(result.stdout.strip()) or result.returncode!=0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime',action='store_true',help='Follow GPU-1 compute activity while the SHAHEEN UI is running.')
    args=parser.parse_args()
    library = ctypes.CDLL('libnvidia-ml.so.1')
    library.nvmlErrorString.restype = ctypes.c_char_p
    library.nvmlDeviceGetHandleByUUID.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    library.nvmlDeviceGetNumFans.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
    library.nvmlDeviceSetFanSpeed_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint]
    library.nvmlDeviceSetDefaultFanSpeed_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    for name in ['nvmlDeviceGetTargetFanSpeed', 'nvmlDeviceGetFanSpeed_v2']:
        getattr(library, name).argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_uint)]
    def check(result):
        if result:
            raise RuntimeError(library.nvmlErrorString(result).decode())
    def publish(mode):
        readings = []
        for fan in range(count.value):
            target, actual = ctypes.c_uint(), ctypes.c_uint()
            check(library.nvmlDeviceGetTargetFanSpeed(device, fan, ctypes.byref(target)))
            check(library.nvmlDeviceGetFanSpeed_v2(device, fan, ctypes.byref(actual)))
            readings.append(dict(fan=fan, target=target.value, reported=actual.value))
        path = ROOT / ('logs/shaheen_gpu1_runtime_fans.json' if args.runtime else 'logs/sama_8b_training_fans.json')
        temporary = path.with_suffix('.tmp.json')
        temporary.write_text(json.dumps(dict(mode=mode, gpu_uuid=GPU.decode(), fans=readings, updated_at=time.time()), indent=2))
        temporary.replace(path)
    check(library.nvmlInit_v2())
    device = ctypes.c_void_p(); count = ctypes.c_uint()
    check(library.nvmlDeviceGetHandleByUUID(GPU, ctypes.byref(device)))
    # Restore the user's maximum cap after a reboot, without raising a lower cap.
    library.nvmlDeviceGetPowerManagementLimit.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint)]
    library.nvmlDeviceSetPowerManagementLimit.argtypes=[ctypes.c_void_p,ctypes.c_uint]
    power=ctypes.c_uint();check(library.nvmlDeviceGetPowerManagementLimit(device,ctypes.byref(power)))
    if power.value>200000:check(library.nvmlDeviceSetPowerManagementLimit(device,200000))
    check(library.nvmlDeviceGetNumFans(device, ctypes.byref(count)))
    try:
        mode = None
        deadline = time.monotonic() + 300
        while True:
            active = (populated(GROUP) or runtime_active()) if args.runtime else populated(GROUP)
            desired = 'full' if active else 'automatic'
            if desired != mode or active:
                for fan in range(count.value):
                    check(library.nvmlDeviceSetFanSpeed_v2(device, fan, 100) if active else library.nvmlDeviceSetDefaultFanSpeed_v2(device, fan))
                mode = desired
            publish(mode)
            if active or (args.runtime and populated(UI_GROUP)):
                deadline = time.monotonic() + 300
            elif time.monotonic() > deadline:
                break
            time.sleep(3)
    finally:
        for fan in range(count.value):
            library.nvmlDeviceSetDefaultFanSpeed_v2(device, fan)
        publish('automatic')
        library.nvmlShutdown()


if __name__ == '__main__':
    def stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    try:
        main()
    except KeyboardInterrupt:
        pass
