#!/usr/bin/env python3
"""Read-only, CPU-only progress for the fixed-checkpoint all-source audit."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'SDP-sama/all_examples_8b_v8'


def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}


def snapshot():
    files=list((OUT/'predictions').glob('*.json'));fresh=0;reused=0;complete=Counter();seconds=0
    for path in files:
        value=read(path);replies=value.get('replies',{})
        if len(replies)==5:complete[value['variant']]+=1
        for reply in replies.values():
            if reply.get('evaluation_reused_saved_generation'):reused+=1
            else:fresh+=1;seconds+=reply.get('generation_seconds',0)
    manifest=read(OUT/'manifest.json');total=manifest.get('expected_replies',1710)
    worker=read(OUT/'worker_progress.json')
    state=subprocess.run(['systemctl','--user','show','sdp-sama-8b-finetune.service','-p','ActiveState','-p','MemoryCurrent'],capture_output=True,text=True)
    gpu=subprocess.run(['nvidia-smi','-i','1','--query-gpu=temperature.gpu,memory.used,utilization.gpu,power.limit,fan.speed',
                        '--format=csv,noheader'],capture_output=True,text=True)
    return dict(complete=bool(read(OUT/'results.json').get('technical_checks_passed')),
        complete_videos_by_model=dict(complete),replies_completed=fresh+reused,replies_expected=total,
        fresh_replies=fresh,reused_replies=reused,remaining_replies=total-fresh-reused,
        approximate_remaining_generation_minutes=round((total-fresh-reused)*(seconds/fresh)/60,1) if fresh else None,
        worker=worker,worker_age_seconds=round(time.time()-worker.get('updated_at',time.time())),
        service=state.stdout.strip(),gpu1=gpu.stdout.strip())


if __name__=='__main__':
    value=snapshot()
    if '--compact' in sys.argv:
        print(json.dumps({k:value[k] for k in ['complete','complete_videos_by_model','replies_completed',
            'remaining_replies','approximate_remaining_generation_minutes','service','gpu1']},separators=(',',':')))
    else:print(json.dumps(value,indent=2))
