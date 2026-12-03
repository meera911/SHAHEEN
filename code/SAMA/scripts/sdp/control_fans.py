#!/usr/bin/env python3
"""Control NVIDIA fans through NVML without depending on Xorg or Coolbits.

Read: python3 control_fans.py --status
Set: sudo python3 control_fans.py --percent 60
Restore automatic cooling: sudo python3 control_fans.py --auto
API: https://docs.nvidia.com/deploy/archive/R535/nvml-api/group__nvmlDeviceCommands.html
"""
import argparse
import ctypes as c
import json
import os
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = p.add_mutually_exclusive_group()
    action.add_argument('--status', action='store_true')
    action.add_argument('--percent', type=int)
    action.add_argument('--auto', action='store_true')
    p.add_argument('--gpu', type=int, help='Limit to one physical GPU index; default: all GPUs')
    args = p.parse_args()
    if args.percent is not None and not 30 <= args.percent <= 100:
        p.error('--percent must be between 30 and 100')
    writing = args.percent is not None or args.auto
    if writing and os.geteuid() != 0:
        p.error('Fan writes require administrator permission. Run this command with sudo.')
    nv = c.CDLL('libnvidia-ml.so.1')
    signatures = {
        'nvmlInit_v2': [], 'nvmlShutdown': [],
        'nvmlDeviceGetCount_v2': [c.POINTER(c.c_uint)],
        'nvmlDeviceGetHandleByIndex_v2': [c.c_uint, c.POINTER(c.c_void_p)],
        'nvmlDeviceGetNumFans': [c.c_void_p, c.POINTER(c.c_uint)],
        'nvmlDeviceGetTemperature': [c.c_void_p, c.c_uint, c.POINTER(c.c_uint)],
        'nvmlDeviceGetFanSpeed_v2': [c.c_void_p, c.c_uint, c.POINTER(c.c_uint)],
        'nvmlDeviceGetTargetFanSpeed': [c.c_void_p, c.c_uint, c.POINTER(c.c_uint)],
        'nvmlDeviceSetFanSpeed_v2': [c.c_void_p, c.c_uint, c.c_uint],
        'nvmlDeviceSetDefaultFanSpeed_v2': [c.c_void_p, c.c_uint],
    }
    for name, signature in signatures.items():
        function = getattr(nv, name)
        function.argtypes, function.restype = signature, c.c_int
    nv.nvmlErrorString.argtypes, nv.nvmlErrorString.restype = [c.c_int], c.c_char_p

    def call(name, *values):
        result = getattr(nv, name)(*values)
        if result:
            raise RuntimeError(f'{name}: {nv.nvmlErrorString(result).decode()} (code {result})')

    def query(name, *values):
        value = c.c_uint()
        call(name, *values, c.byref(value))
        return value.value

    call('nvmlInit_v2')
    changed = []
    try:
        count = query('nvmlDeviceGetCount_v2')
        indices = [args.gpu] if args.gpu is not None else list(range(count))
        if any(i < 0 or i >= count for i in indices):
            raise ValueError(f'GPU index must be between 0 and {count - 1}')
        devices = []
        for index in indices:
            handle = c.c_void_p()
            call('nvmlDeviceGetHandleByIndex_v2', index, c.byref(handle))
            devices.append((index, handle, query('nvmlDeviceGetNumFans', handle)))
        if writing:
            try:
                for _, handle, fans in devices:
                    for fan in range(fans):
                        if args.auto:
                            call('nvmlDeviceSetDefaultFanSpeed_v2', handle, fan)
                        else:
                            call('nvmlDeviceSetFanSpeed_v2', handle, fan, args.percent)
                        changed.append((handle, fan))
            except Exception:
                # Restore automatic cooling if only some fans accepted the change.
                for handle, fan in changed:
                    nv.nvmlDeviceSetDefaultFanSpeed_v2(handle, fan)
                raise
            time.sleep(2)
        result = []
        for index, handle, fans in devices:
            result.append(dict(gpu=index, temperature_c=query('nvmlDeviceGetTemperature', handle, 0),
                fans=[dict(fan=fan, target_percent=query('nvmlDeviceGetTargetFanSpeed', handle, fan),
                           reported_percent=query('nvmlDeviceGetFanSpeed_v2', handle, fan)) for fan in range(fans)]))
        print(json.dumps(result, indent=2))
    finally:
        nv.nvmlShutdown()


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(1)
