#!/usr/bin/env python3
"""Record an early stop only after a saved checkpoint and two unimproved validation checks."""
import hashlib
import json
import subprocess
import time
from finetune_8b_v3 import OUT,STORAGE
from test_sama_videos import save_json


def main():
    active=subprocess.run(['systemctl','--user','is-active','sdp-sama-8b-finetune.service'],capture_output=True,text=True)
    if active.stdout.strip()=='active':raise ValueError('Stop the training service at a saved checkpoint before finalizing.')
    resume=json.loads((STORAGE/'checkpoints/resume.json').read_text())
    metadata=json.loads((STORAGE/'adapter/training_metadata.json').read_text())
    design=json.loads((OUT/'data_summary.json').read_text())
    checks=sorted((int(path.stem.rsplit('_',1)[1]),json.loads(path.read_text())) for path in OUT.glob('validation_step_*.json'))
    step=resume['optimizer_step'];selected=metadata['optimizer_step']
    recent=[(number,value) for number,value in checks if selected<number<=step]
    if step<80 or len(recent)<2 or any(value['score']>metadata['validation_quality']['score'] for _,value in recent[-2:]):
        raise ValueError('There are not two saved validation checks without an improved selected checkpoint.')
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    weights=load_file(str(STORAGE/'adapter/adapter_model.safetensors'),device='cpu')
    first=next(tensor for name,tensor in weights.items() if 'lora_B' in name)
    change=float(first.abs().sum())
    if not change>0:raise ValueError('The selected adapter has no weight changes.')
    history=[json.loads(line) for line in (OUT/'training_history.jsonl').read_text().splitlines()]
    start=min(row['updated_at'] for row in history if row['stage']=='Training language adapters')
    summary=dict(stage='train',passed=True,optimizer_steps=step,planned_optimizer_steps=design['optimizer_steps'],
        selected_optimizer_step=selected,stopped_early=True,stop_reason='No selected-checkpoint improvement across the last two validation checks.',
        early_stop_checks=[number for number,_ in recent[-2:]],adapter=str(STORAGE/'adapter'),
        initial_validation_loss=resume['baseline_validation_loss'],validation_loss=metadata['validation_loss'],
        weight_change_l1=change,trainable_parameters=sum(t.numel() for t in weights.values()),
        peak_gpu_mb=max(row.get('peak_gpu_mb',0) for row in history),seconds=round(time.time()-start),
        baseline_quality=resume['baseline_quality'],validation_quality=metadata['validation_quality'],
        human_review_required=True,trained_for_temporal_localization=False,
        adapter_sha256=hashlib.sha256((STORAGE/'adapter/adapter_model.safetensors').read_bytes()).hexdigest())
    save_json(OUT/'train_result.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['baseline_quality','validation_quality']},indent=2))


if __name__=='__main__':main()
