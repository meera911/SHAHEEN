#!/usr/bin/env python3
"""Guarded single-GPU pilot using supplied video categories and event intervals."""
import argparse
import copy
import gc
import hashlib
import json
import math
import os
import random
import re
from pathlib import Path
from types import SimpleNamespace

from prepare_8b_v6 import OUT, STORAGE, OLD_FEATURES, STEPS, digest, read, preflight
from resume_work import GPU_UUID
from test_sama_videos import save_json


def canonical_design(value):
    # JSON object keys are strings after reading a saved design (e.g. turn 4).
    return json.loads(json.dumps(value))


def generation_row(row):
    result=copy.deepcopy(row)
    for m in result['messages']:
        if m['role']=='assistant': m['content']=''
    return result


def training_history(row,turn):
    # Teacher forcing is explicit SFT supervision, never validation context.
    with_history=int(hashlib.sha256(row['id'].encode()).hexdigest()[:8],16)%2==0
    return row['messages'][:turn*2] if turn>=0 and with_history else []


def parse_interval(text,duration):
    text=text.strip()
    if text.startswith('```'):
        text=re.sub(r'^```(?:json)?\s*|\s*```$','',text,flags=re.I).strip()
    try: value=json.loads(text)
    except (ValueError,TypeError): return dict(valid=False,interval=None,reason='not_json')
    if not isinstance(value,dict) or set(value)!={'start_seconds','end_seconds'}:
        return dict(valid=False,interval=None,reason='wrong_fields')
    a,b=value['start_seconds'],value['end_seconds']
    if a is None and b is None: return dict(valid=True,interval=None)
    if (type(a) not in (int,float) or type(b) not in (int,float) or
        not math.isfinite(a) or not math.isfinite(b) or not 0<=a<b<=duration+.001):
        return dict(valid=False,interval=None,reason='invalid_bounds')
    return dict(valid=True,interval=[a,b])


def interval_iou(a,b):
    if a is None or b is None: return 0.
    intersection=max(0,min(a[1],b[1])-max(a[0],b[0]))
    return intersection/(max(a[1],b[1])-min(a[0],b[0]))


def metrics(predictions):
    n=len(predictions);normal=[p for p in predictions if not p['has_violation']]
    events=[p for p in predictions if p['has_violation']]
    correct=sum(p['predicted_category']==p['reference_category'] for p in predictions)
    normal_fp=sum(p['predicted_category'] is not None and int(p['predicted_category'][-2:])<18 for p in normal)
    normal_time_correct=sum(p['time_prediction']['valid'] and p['time_prediction']['interval'] is None for p in normal)
    tiou=sum(p['temporal_iou'] for p in events)/max(1,len(events))
    valid_events=[p for p in events if p['time_prediction']['valid'] and p['time_prediction']['interval'] is not None]
    return dict(score=correct/n-.25*normal_fp/max(1,len(normal))+.5*tiou+.25*normal_time_correct/max(1,len(normal)),
        category_correct=correct,videos=n,normal_videos=len(normal),event_videos=len(events),normal_category_false_positives=normal_fp,
        invalid_categories=sum(p['predicted_category'] is None for p in predictions),
        valid_timestamp_outputs=sum(p['time_prediction']['valid'] for p in predictions),normal_timestamp_correct=normal_time_correct,
        normal_timestamp_false_events=sum(p['time_prediction']['valid'] and p['time_prediction']['interval'] is not None for p in normal),
        event_mean_temporal_iou=tiou,full_clip_baseline_mean_temporal_iou=sum(p['full_clip_iou'] for p in events)/max(1,len(events)),
        event_recall_at_iou={str(t):sum(p['temporal_iou']>=t for p in events)/max(1,len(events)) for t in (.3,.5,.7)},
        boundary_mae_seconds_valid_event_predictions=(sum(abs(p['time_prediction']['interval'][i]-p['reference_interval'][i])
            for p in valid_events for i in (0,1))/(2*len(valid_events))) if valid_events else None,
        valid_event_interval_predictions=len(valid_events))


def recover_completed_training():
    """A final checkpoint can outlive interruption before the result marker write."""
    p=STORAGE/'checkpoints/resume.json'
    if not p.exists() or (OUT/'train_result.json').exists(): return False
    resume=read(p)
    if resume.get('optimizer_step')!=STEPS: return False
    meta=read(STORAGE/'adapter/training_metadata.json')
    if meta['optimizer_step']!=STEPS or not (OUT/f'validation_step_{STEPS:04d}.json').exists():
        raise ValueError('Completed checkpoint lacks matching selection evidence.')
    save_json(OUT/'train_result.json',dict(passed=True,optimizer_steps=STEPS,planned_optimizer_steps=STEPS,
        adapter=str(STORAGE/'adapter'),initial_validation_loss=resume['baseline_validation_loss'],
        validation_loss=resume['best_validation_loss'],baseline_quality=resume['baseline_quality'],validation_quality=resume['best_quality'],
        recovered_from_committed_final_checkpoint=True,temporal_text_supervision=True,
        trained_for_temporal_localization=False,production_approved=False,human_review_required=True))
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',required=True,choices=['check','cache','pilot','train','evaluate'])
    args=parser.parse_args()
    summary,data,planned,cov=preflight(verify_videos=args.stage=='cache')
    if args.stage=='check':
        print(json.dumps(dict(ready=True,coverage=cov,gpu_used=False),indent=2)); return
    if args.stage=='train' and recover_completed_training(): return
    if os.environ.get('SAMA_8B_GUARDED_CONTROLLER_PID')!=str(os.getppid()):
        raise ValueError('Use run_8b_finetuning.py --v6 for guarded GPU work.')
    from run_8b_finetuning import fans_ready
    from resume_work import gpu_readings
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID or not fans_ready():
        raise ValueError('Only GPU 1 with fan targets at 100% is permitted.')
    gpu_readings(200)
    import torch
    import finetune_sama_8b as engine
    from finetune_8b_v2_pilot import build_item,category_menu
    from finetune_8b_v3 import category_processor
    from run_sama import load_runtime,parse_args,read_frames
    if torch.cuda.device_count()!=1: raise ValueError('Only one GPU may be visible.')
    torch.set_num_threads(2);random.seed(20261201);torch.manual_seed(20261201)
    STORAGE.mkdir(parents=True,exist_ok=True);engine.ROOT=OUT;engine.STORAGE=STORAGE
    design=dict(schema='sama-8b-v6-temporal-text-pilot',prepared_sha256=digest(OUT/'data_summary.json'),
        recipe=engine.RECIPE,base_revision=read(engine.MODEL/'weights_manifest.json')['revision'],
        initialization='Original SAMA 8B, no earlier adapter',learning_rate=3e-5,lora_rank=8,
        lora_targets=['wqkv','wo','w1','w2','w3'],optimizer_steps=STEPS,evaluation_every=STEPS,
        first_selection_coverage=cov,reference_history_in_generation=False,
        reference_history_in_training='Deterministic 50% source mix, clean supplied history versus independent questions.',
        generated_history_training=False,full_clip_sampling=True,temporal_text_supervision=True,
        selection='category accuracy - 0.25 normal category FP rate + 0.5 event mean tIoU + 0.25 normal null-timestamp accuracy; NLL breaks ties.',
        max_prefix_tokens=1888,max_total_tokens=2048,penalty_supervision=False,
        exact_keyframe_supervision=False,pixel_mask_supervision=False,production_approved=False)
    design=canonical_design(design)
    design_path=OUT/'pilot_design.json'
    if design_path.exists() and read(design_path)!=design: raise ValueError('V6 design changed; use a new version.')
    save_json(design_path,design);design_hash=digest(design_path)
    if args.stage!='cache':
        cached=read(OUT/'cache_result.json')
        if not cached.get('passed') or cached['design_sha256']!=design_hash: raise ValueError('Matching V6 cache is required.')
    if args.stage in ('train','evaluate'):
        if not read(OUT/'pilot_result.json').get('passed'): raise ValueError('Pass the bounded memory pilot first.')
    engine.progress('Loading original 8B for V6 '+args.stage)
    model,tokenizer=load_runtime(parse_args(['--model',str(engine.MODEL),'--load-in-4bit','--max-new-tokens','96']))
    if args.stage=='cache':
        folder=STORAGE/'features';folder.mkdir(exist_ok=True)
        with torch.no_grad():
            for num,row in enumerate(data['train']+data['validation'],1):
                path=folder/(row['id']+'.turn4.pt');question=row['messages'][8]['content']
                if path.exists():
                    existing=torch.load(path,map_location='cpu')
                    if (existing['recipe']!=engine.RECIPE or existing['source_sha256']!=row['source_video_sha256'] or
                        existing['question']!=question or existing.get('design_sha256')!=design_hash): raise ValueError('Stale timing cache.')
                    del existing;continue
                engine.progress('Caching new timing-question features',video=row['video_id'],video_index=num,videos=47)
                images=read_frames(row['video'],row['sampled_frame_indices'])
                pixels=torch.stack([model.transformer(image) for image in images]).to('cuda',dtype=torch.float16)
                features=torch.cat([model.extract_feature(batch) for batch in pixels.split(2)],dim=0)
                temporal=model.spatial_temporal_token_generation(features,[[question]],[len(images)],None,None,None,None,None)
                dense=[round(i*(len(images)-1)/4) for i in range(5)]
                visual=torch.cat([features[dense].flatten(0,1),temporal[0].reshape(-1,features.shape[-1])],dim=0)
                temporary=path.with_suffix('.partial')
                torch.save(dict(visual=visual.detach().to('cpu',dtype=torch.float16),recipe=engine.RECIPE,
                    source_sha256=row['source_video_sha256'],question=question,design_sha256=design_hash),temporary)
                temporary.replace(path);engine.release_cache([path])
                del pixels,features,temporal,visual,images;gc.collect();torch.cuda.empty_cache()
        save_json(OUT/'cache_result.json',dict(passed=True,design_sha256=design_hash,sources=47,new_questions=1,reused_questions=4));return
    metadata=SimpleNamespace(template=copy.deepcopy(model.template),patch_token=model.patch_token,bot_name=model.bot_name)
    menu=category_menu();context_token=model.img_context_token_id
    eos=tokenizer.encode(metadata.template['SUFFIX'],add_special_tokens=False)[0]
    def load_item(row,turn,history=None,generation=False):
        original_turn=2 if turn==-1 else turn
        folder=STORAGE/'features' if original_turn==4 else OLD_FEATURES
        cached=torch.load(folder/(row['id']+f'.turn{original_turn}.pt'),map_location='cpu')
        question=row['messages'][2*original_turn]['content'].replace('<video>\n','')
        if (cached['recipe']!=engine.RECIPE or cached['source_sha256']!=row['source_video_sha256'] or
            cached['question']!=question or (original_turn==4 and cached.get('design_sha256')!=design_hash)):
            raise ValueError('Mismatched feature cache: '+row['id'])
        source=generation_row(row) if generation else row
        h=(history or []) if generation else training_history(row,turn) if history is None else history
        while True:
            item=build_item(metadata,tokenizer,source,turn,cached['visual'],menu,history_override=h)
            if item['prefix_length']<=1888: break
            if not h: raise ValueError('V6 prompt exceeds the tested inference context budget.')
            h=h[2:]
        return item
    valid_ids=['SDP-'+str(i).zfill(2) for i in range(1,21)]
    constraint=category_processor([tokenizer.encode(s,add_special_tokens=False) for s in valid_ids],tokenizer.bos_token_id,eos)
    def generate(language,row,turn,history=None):
        item=load_item(row,turn,history,generation=True);n=item['prefix_length']
        item['input_ids']=item['input_ids'][:n];item['labels']=item['labels'][:n]
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            values,_=engine.embeddings(language,item,context_token)
            generated=language.generate(inputs_embeds=values,
                attention_mask=torch.ones(values.shape[:2],device='cuda',dtype=torch.long),
                max_new_tokens=12 if turn==-1 else 64 if turn==4 else 96,
                logits_processor=[constraint] if turn==-1 else None,
                do_sample=False,use_cache=True,bos_token_id=tokenizer.bos_token_id,eos_token_id=eos,pad_token_id=tokenizer.eos_token_id)
            return tokenizer.decode(generated[0],skip_special_tokens=True).strip()
    def quality(language,examples,token,step):
        language.eval();predictions=[]
        for row in data['validation']:
            category=generate(language,row,-1);text=generate(language,row,4)
            timing=parse_interval(text,row['clip_duration_seconds']);target=row['bounded_interval_seconds']
            predictions.append(dict(video_id=row['video_id'],has_violation=row['has_violation'],
                reference_category=row['class_id'],predicted_category=category if category in valid_ids else None,
                category_output=category,reference_interval=target,time_output=text,time_prediction=timing,
                temporal_iou=interval_iou(timing['interval'],target) if timing['valid'] else 0.,
                full_clip_iou=interval_iou([0,row['clip_duration_seconds']],target)))
        result=dict(**metrics(predictions),predictions=predictions,reference_history_supplied=False,
            constrained_categories_guarantee_format_only=True,scope='15 fixed validation clips; selection data, not an independent test.',
            temporal_text_supervision=True,production_approved=False)
        save_json(OUT/f'validation_step_{step:04d}.json',result);language.train();return result
    original=engine.language_only
    engine.language_only=lambda m:original(m,target_modules=design['lora_targets'])
    engine.load_example=load_item
    if args.stage=='evaluate':
        if not read(OUT/'train_result.json').get('passed'): raise ValueError('Training must finish first.')
        language=engine.language_only(model);del model;gc.collect();torch.cuda.empty_cache()
        val=data['validation'];selected=[r for r in val if not r['has_violation']]+[r for r in val if r['has_violation']][:4]
        def dialogues(label):
            language.eval();results=[]
            for row in selected:
                history=[];turns=[]
                for t in range(5):
                    answer=generate(language,row,t,history);q=row['messages'][2*t]['content'].replace('<video>\n','')
                    turns.append(dict(question=q,answer=answer))
                    history.extend([dict(role='user',content=q),dict(role='assistant',content=answer)])
                results.append(dict(video_id=row['video_id'],reference_category=row['class_id'],turns=turns))
            save_json(OUT/('generated_dialogues_'+label+'.json'),dict(conversations=results,generated_history=True,
                reference_answers_supplied=False,manual_factual_grading_required=True))
        dialogues('base')
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(language,load_file(str(STORAGE/'adapter/adapter_model.safetensors')))
        final=quality(language,[],context_token,STEPS)
        dialogues('v6')
        baseline=read(OUT/'validation_step_0000.json')
        improved=final['score']>baseline['score']
        save_json(OUT/'evaluation.json',dict(technical_checks_passed=True,baseline=baseline,candidate=final,
            selection_score_improved=improved,test_used=False,temporal_text_supervision=True,
            dedicated_temporal_head_trained=False,exact_keyframe_supervision=False,pixel_masks_trained=False,
            production_approved=False,review_required=True,
            next_step='Review free-running dialogues and temporal errors before expanding the training set or updating SHAHEEN.',
            runtime_temporal_metadata_integration_required=True))
        return
    if args.stage=='pilot':
        events=[r for r in data['train'] if r['has_violation']];normal=[r for r in data['train'] if not r['has_violation']]
        longest=max(data['train'],key=lambda r:sum(len(m['content']) for m in r['messages']))
        plan=[(r,t) for r in (longest,normal[0]) for t in (-1,0,1,2,3,4)]+[(r,4) for r in events[:4]]
        validation=[next(r for r in data['validation'] if not r['has_violation']),next(r for r in data['validation'] if r['has_violation'])]
        engine.training_examples=lambda _:plan
        engine.validation_examples=lambda rs:[(r,t) for r in rs for t in (-1,4)]
        engine.quality_hook=None;steps=4;interval=4
    else:
        if not read(OUT/'pilot_result.json').get('passed'): raise ValueError('Memory pilot is required.')
        engine.training_examples=lambda _:planned
        engine.validation_examples=lambda rs:[(r,t) for r in rs for t in (-1,0,1,2,3,4)]
        engine.quality_hook=quality;steps=STEPS;interval=STEPS;validation=data['validation']
    engine.train(SimpleNamespace(stage=args.stage,max_steps=steps,accumulation=4,learning_rate=design['learning_rate'],
        shuffle_examples=False,eval_every=interval,checkpoint_every=8,early_stopping_patience=0),
        model,tokenizer,data['train'],validation)
    p=OUT/(args.stage+'_result.json');result=read(p)
    result.update(temporal_text_supervision=True,production_approved=False,design_sha256=design_hash)
    save_json(p,result)


if __name__=='__main__':main()
