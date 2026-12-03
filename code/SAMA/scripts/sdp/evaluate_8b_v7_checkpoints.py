#!/usr/bin/env python3
"""Inspect earlier V7 snapshots with frozen prompts and no new optimizer work."""
import argparse
import copy
import gc
import json
import os
from types import SimpleNamespace

import prepare_8b_v6 as v6
import prepare_8b_v7 as v7
from prepare_8b_v6 import digest,read,OLD_FEATURES
from finetune_8b_v6 import generation_row,parse_interval,interval_iou,metrics
from resume_work import GPU_UUID
from test_sama_videos import save_json

OUT=v7.OUT/'checkpoint_audit'
CHECKPOINTS=(8,16,24,32)


def assessment(predictions,baseline):
    result=metrics(predictions)
    events=[p for p in predictions if p['has_violation']]
    detected=sum(p['predicted_category'] is not None and int(p['predicted_category'][-2:])<18 for p in events)
    result.update(event_detection_correct=detected,event_detection_total=len(events))
    checks=dict(category_correct=result['category_correct']>=baseline['category_correct'],
        event_detection=detected>=baseline['event_detection_correct'],
        event_timing=result['event_mean_temporal_iou']>=baseline['event_mean_temporal_iou'])
    result['non_regression_checks']=checks
    result['non_regression_passed']=all(checks.values())
    result['false_alarms_reduced']=(result['normal_category_false_positives']<baseline['normal_category_false_positives'] or
        result['normal_timestamp_false_events']<baseline['normal_timestamp_false_events'])
    result['qualifies_for_further_review']=result['non_regression_passed'] and result['false_alarms_reduced']
    # Free-running conversations are assessed separately after this screening.
    result['screening_score']=(result['category_correct']/result['videos']
        -.5*result['normal_category_false_positives']/max(1,result['normal_videos'])
        +.5*result['event_mean_temporal_iou']+.25*result['normal_timestamp_correct']/max(1,result['normal_videos']))
    return result


def preflight(root=OUT):
    _,data,_,_=v7.preflight()
    manifest=read(root/'manifest.json')
    if manifest['schema']!='sama-v7-earlier-checkpoint-audit-v1' or manifest['optimizer_steps']!=list(CHECKPOINTS):
        raise ValueError('Unexpected checkpoint-audit design.')
    for path,expected in manifest['input_sha256'].items():
        if digest(path)!=expected: raise ValueError('Checkpoint audit input changed: '+path)
    return manifest,data


def prepare():
    v7.preflight()
    paths=[v7.OUT/'data_summary.json',v7.OUT/'validation.jsonl',v7.OUT/'validation_step_0000.json',v7.OUT/'evaluation.json',
        v6.OUT/'pilot_design.json']
    for step in CHECKPOINTS:
        folder=v7.STORAGE/'checkpoints'/f'step-{step:06d}'
        paths.extend([folder/'adapter_model.safetensors',folder/'adapter_config.json'])
    design=dict(schema='sama-v7-earlier-checkpoint-audit-v1',optimizer_steps=list(CHECKPOINTS),
        input_sha256={str(p):digest(p) for p in paths},training_performed=False,test_used=False,
        validation_used_for_selection=True,production_approved=False,
        limitations=['Post-hoc development analysis; validation has been reused across experiments.',
                    'Early snapshots precede complete V7 source/task exposure.',
                    'Only two normal validation videos; independent reliability is not established.'],
        criteria='Reduce normal false alarms without decreasing V6 category-correct count, event-detection count or mean event temporal IoU.',
        limits=dict(physical_gpu=1,power_w=200,cpu_threads=2,memory_max_gib=14,fan_target_percent=100))
    OUT.mkdir(exist_ok=True);p=OUT/'manifest.json'
    if p.exists() and read(p)!=design: raise ValueError('Existing checkpoint audit differs; create a new version.')
    save_json(p,design);preflight()
    print(json.dumps(dict(ready=True,checkpoints=list(CHECKPOINTS),validation_videos=15,training_performed=False)))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args()
    if args.prepare_only:prepare();return
    manifest,data=preflight();manifest_sha=digest(OUT/'manifest.json')
    if os.environ.get('SAMA_8B_GUARDED_CONTROLLER_PID')!=str(os.getppid()): raise ValueError('Use the guarded --v7-checkpoints controller.')
    from run_8b_finetuning import fans_ready
    from resume_work import gpu_readings
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID or not fans_ready(): raise ValueError('GPU 1 and fan targets at 100% are required.')
    gpu_readings(200)
    import torch
    import finetune_sama_8b as engine
    from finetune_8b_v2_pilot import build_item,category_menu
    from finetune_8b_v3 import category_processor
    from run_sama import load_runtime,parse_args
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    if torch.cuda.device_count()!=1: raise ValueError('Only one GPU may be visible.')
    torch.set_num_threads(2);engine.ROOT=OUT
    engine.progress('Loading SAMA 8B for inference-only checkpoint comparison')
    model,tokenizer=load_runtime(parse_args(['--model',str(engine.MODEL),'--load-in-4bit','--max-new-tokens','96']))
    metadata=SimpleNamespace(template=copy.deepcopy(model.template),patch_token=model.patch_token,bot_name=model.bot_name)
    context_token=model.img_context_token_id;eos=tokenizer.encode(metadata.template['SUFFIX'],add_special_tokens=False)[0]
    language=engine.language_only(model,target_modules=['wqkv','wo','w1','w2','w3']);del model;gc.collect();torch.cuda.empty_cache()
    language.requires_grad_(False);language.eval();menu=category_menu()
    ids=[f'SDP-{n:02d}' for n in range(1,21)]
    constraint=category_processor([tokenizer.encode(s,add_special_tokens=False) for s in ids],tokenizer.bos_token_id,eos)
    cache_design=digest(v6.OUT/'pilot_design.json')
    def generate(row,turn,history=None):
        t=2 if turn==-1 else turn;folder=v6.STORAGE/'features' if t==4 else OLD_FEATURES
        cached=torch.load(folder/(row['id']+f'.turn{t}.pt'),map_location='cpu')
        question=row['messages'][2*t]['content'].replace('<video>\n','')
        if (cached['recipe']!=engine.RECIPE or cached['source_sha256']!=row['source_video_sha256'] or cached['question']!=question
            or (t==4 and cached.get('design_sha256')!=cache_design)): raise ValueError('Mismatched frozen source features.')
        h=history or []
        while True:
            item=build_item(metadata,tokenizer,generation_row(row),turn,cached['visual'],menu,history_override=h)
            if item['prefix_length']<=1888:break
            if not h:raise ValueError('Prompt exceeds the tested context limit.')
            h=h[2:]
        n=item['prefix_length'];item['input_ids']=item['input_ids'][:n];item['labels']=item['labels'][:n]
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            values,_=engine.embeddings(language,item,context_token)
            output=language.generate(inputs_embeds=values,attention_mask=torch.ones(values.shape[:2],device='cuda',dtype=torch.long),
                max_new_tokens=12 if turn==-1 else 64 if turn==4 else 96,logits_processor=[constraint] if turn==-1 else None,
                do_sample=False,use_cache=True,bos_token_id=tokenizer.bos_token_id,eos_token_id=eos,pad_token_id=tokenizer.eos_token_id)
            return tokenizer.decode(output[0],skip_special_tokens=True).strip()
    def load(step):
        path=v7.STORAGE/'checkpoints'/f'step-{step:06d}'/'adapter_model.safetensors'
        status=set_peft_model_state_dict(language,load_file(str(path)))
        if status.unexpected_keys or any('lora_' in k for k in status.missing_keys): raise ValueError('Incomplete checkpoint.')
        language.eval()
    baseline=read(v7.OUT/'validation_step_0000.json');results=[]
    for step in CHECKPOINTS:
        target=OUT/f'step_{step:06d}.json'
        if target.exists():
            previous=read(target)
            if previous['manifest_sha256']!=manifest_sha: raise ValueError('Stale checkpoint results.')
            results.append(previous);continue
        load(step);predictions=[]
        for num,row in enumerate(data['validation'],1):
            engine.progress('Evaluating earlier V7 checkpoint',optimizer_step=step,video=row['video_id'],video_index=num,videos=15)
            category=generate(row,-1);text=generate(row,4);timing=parse_interval(text,row['clip_duration_seconds'])
            interval=row['bounded_interval_seconds']
            predictions.append(dict(video_id=row['video_id'],has_violation=row['has_violation'],reference_category=row['class_id'],
                predicted_category=category if category in ids else None,category_output=category,time_output=text,time_prediction=timing,
                reference_interval=interval,temporal_iou=interval_iou(timing['interval'],interval) if timing['valid'] else 0.,
                full_clip_iou=interval_iou([0,row['clip_duration_seconds']],interval)))
        result=dict(**assessment(predictions,baseline),optimizer_step=step,manifest_sha256=manifest_sha,predictions=predictions,
            reference_history_supplied=False,production_approved=False)
        save_json(target,result);results.append(result)
    best=max(results,key=lambda r:(r['qualifies_for_further_review'],r['non_regression_passed'],r['screening_score'],-r['optimizer_step']))
    load(best['optimizer_step']);dialogues=[]
    selected=[r for r in data['validation'] if not r['has_violation']]+[r for r in data['validation'] if r['has_violation']][:2]
    for row in selected:
        engine.progress('Inspecting checkpoint dialogue behavior',optimizer_step=best['optimizer_step'],video=row['video_id'])
        history=[];turns=[]
        for turn in range(5):
            answer=generate(row,turn,history);q=row['messages'][2*turn]['content'].replace('<video>\n','')
            history.extend([dict(role='user',content=q),dict(role='assistant',content=answer)]);turns.append(dict(question=q,answer=answer))
        dialogues.append(dict(video_id=row['video_id'],has_violation=row['has_violation'],turns=turns,
            time_prediction=parse_interval(turns[-1]['answer'],row['clip_duration_seconds'])))
    save_json(OUT/'generated_dialogues.json',dict(optimizer_step=best['optimizer_step'],conversations=dialogues,
        generated_history=True,reference_answers_supplied=False,manual_factual_review_required=True))
    save_json(OUT/'results.json',dict(technical_checks_passed=True,manifest_sha256=manifest_sha,checkpoints=results,
        baseline={k:v for k,v in baseline.items() if k not in ('predictions','normal_dialogues')},
        selected_optimizer_step=best['optimizer_step'] if best['qualifies_for_further_review'] else None,
        best_exploratory_step=best['optimizer_step'],qualifying_checkpoints=[r['optimizer_step'] for r in results if r['qualifies_for_further_review']],
        training_performed=False,test_used=False,production_approved=False,
        conclusion='Review qualifying snapshots and free-running dialogue before any promotion.' if best['qualifies_for_further_review'] else
            'Earlier snapshots do not improve false alarms while retaining V6 category, event-detection and timing metrics. Retain V6 as the research reference.'))
    engine.progress('Earlier-checkpoint comparison complete',qualifying_checkpoints=[r['optimizer_step'] for r in results if r['qualifies_for_further_review']])


if __name__=='__main__':main()
