#!/usr/bin/env python3
"""Bounded V6 continuation: balanced normal supervision and generated histories."""
import argparse
import copy
import gc
import json
import os
import random
from types import SimpleNamespace

import prepare_8b_v6 as v6data
from prepare_8b_v7 import OUT,STORAGE,INITIAL_ADAPTER,STEPS,TASKS,preflight,repair_sources,validate_rollouts
from prepare_8b_v6 import read,digest,OLD_FEATURES
from finetune_8b_v6 import generation_row,training_history,parse_interval,interval_iou,metrics,canonical_design
from resume_work import GPU_UUID
from test_sama_videos import save_json


def extended_metrics(predictions,normal_dialogues,baseline=None):
    result=metrics(predictions)
    events=[p for p in predictions if p['has_violation']]
    event_detected=sum(p['predicted_category'] is not None and int(p['predicted_category'][-2:])<18 for p in events)
    recovery=sum(d['time_prediction']['valid'] and d['time_prediction']['interval'] is None for d in normal_dialogues)
    result.update(event_detection_correct=event_detected,event_detection_total=len(events),
        generated_history_normal_timestamp_correct=recovery,generated_history_normal_videos=len(normal_dialogues))
    # A model that calls every clip normal must not qualify as an improvement.
    result['non_regression_checks']={} if baseline is None else dict(
        category_correct=result['category_correct']>=baseline['category_correct'],
        event_detection=event_detected>=baseline['event_detection_correct'])
    result['non_regression_passed']=all(result['non_regression_checks'].values())
    result['score']=(result['category_correct']/result['videos']
        -.5*result['normal_category_false_positives']/max(1,result['normal_videos'])
        +.5*result['event_mean_temporal_iou']
        +.25*result['normal_timestamp_correct']/max(1,result['normal_videos'])
        +.25*recovery/max(1,len(normal_dialogues)))
    if not result['non_regression_passed']: result['score']-=100
    return result


def history_for(row,turn,rollouts):
    if turn in (-1,0): return []
    mode=row.get('_history_mode')
    if mode=='independent': return []
    if mode=='reference': return row['messages'][:2*turn]
    if mode=='generated': return rollouts[row['id']]['history'][:2*turn]
    return training_history(row,turn)


def seal_rollouts(summary,data):
    path=OUT/'rollouts_result.json'
    result=read(path);records=validate_rollouts(result,data['train'],summary['initial_adapter_sha256'])
    value=dict(rollouts_sha256=digest(path),prepared_sha256=digest(OUT/'data_summary.json'),
               initial_adapter_sha256=summary['initial_adapter_sha256'])
    seal=OUT/'training_inputs.json'
    if seal.exists() and read(seal)!=value: raise ValueError('Sealed training histories changed.')
    save_json(seal,value)
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['check','rollouts','pilot','train','evaluate'],required=True)
    args=parser.parse_args()
    summary,data,planned,cov=preflight(verify_videos=args.stage=='rollouts',require_rollouts=args.stage in ('pilot','train','evaluate'))
    if args.stage=='check':
        print(json.dumps(dict(ready=True,coverage=cov,gpu_used=False),indent=2));return
    if os.environ.get('SAMA_8B_GUARDED_CONTROLLER_PID')!=str(os.getppid()):
        raise ValueError('Launch GPU work through run_8b_finetuning.py --v7.')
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
    torch.set_num_threads(2);random.seed(20261202);torch.manual_seed(20261202)
    STORAGE.mkdir(exist_ok=True);engine.ROOT=OUT;engine.STORAGE=STORAGE
    design=canonical_design(dict(schema='sama-8b-v7-balanced-history-repair',prepared_sha256=digest(OUT/'data_summary.json'),
        initialization='V6 selected adapter on original SAMA 8B',initial_adapter_sha256=summary['initial_adapter_sha256'],
        optimizer_steps=STEPS,learning_rate=summary['learning_rate'],accumulation=4,normal_training_fraction=.5,
        tasks=TASKS,first_selection_coverage=cov,lora_targets=['wqkv','wo','w1','w2','w3'],
        generated_history_training=True,reference_answers_in_generation=False,
        selection='category accuracy - 0.5 normal category FP rate + 0.5 event mean tIoU + 0.25 independent normal null rate + 0.25 generated-history normal null rate; penalize category/detection regression by 100.',
        full_clip_uniform_sampling=True,temporal_text_supervision=True,production_approved=False))
    p=OUT/'pilot_design.json'
    if p.exists() and read(p)!=design: raise ValueError('V7 design changed; create a new version.')
    save_json(p,design)
    rollouts=seal_rollouts(summary,data) if args.stage!='rollouts' else {}
    if args.stage in ('train','evaluate') and not read(OUT/'pilot_result.json').get('passed'):
        raise ValueError('Pass the V7 memory pilot first.')
    if args.stage=='train':
        resume=STORAGE/'checkpoints/resume.json'
        if resume.exists() and read(resume).get('optimizer_step')==STEPS:
            checkpoint=read(resume);meta=read(STORAGE/'adapter/training_metadata.json')
            if meta['optimizer_step']!=STEPS or not (OUT/f'validation_step_{STEPS:04d}.json').exists():
                raise ValueError('Final V7 checkpoint lacks matching selection evidence.')
            save_json(OUT/'train_result.json',dict(passed=True,optimizer_steps=STEPS,adapter=str(STORAGE/'adapter'),
                recovered_from_committed_checkpoint=True,baseline_quality=checkpoint['baseline_quality'],
                validation_quality=checkpoint['best_quality'],production_approved=False));return
    engine.progress('Loading SAMA 8B with V6 initialization',phase=args.stage)
    model,tokenizer=load_runtime(parse_args(['--model',str(engine.MODEL),'--load-in-4bit','--max-new-tokens','96']))
    metadata=SimpleNamespace(template=copy.deepcopy(model.template),patch_token=model.patch_token,bot_name=model.bot_name)
    context_token=model.img_context_token_id;menu=category_menu()
    eos=tokenizer.encode(metadata.template['SUFFIX'],add_special_tokens=False)[0]
    cache_design_sha=digest(v6data.OUT/'pilot_design.json')
    def load_item(row,turn,history=None,generation=False):
        t=2 if turn==-1 else turn
        folder=v6data.STORAGE/'features' if t==4 else OLD_FEATURES
        cached=torch.load(folder/(row['id']+f'.turn{t}.pt'),map_location='cpu')
        question=row['messages'][2*t]['content'].replace('<video>\n','')
        if (cached['recipe']!=engine.RECIPE or cached['source_sha256']!=row['source_video_sha256'] or
            cached['question']!=question or (t==4 and cached.get('design_sha256')!=cache_design_sha)):
            raise ValueError('V7 feature cache does not match the supplied source/question.')
        h=(history or []) if generation else history_for(row,turn,rollouts) if history is None else history
        source=generation_row(row) if generation else row
        while True:
            item=build_item(metadata,tokenizer,source,turn,cached['visual'],menu,history_override=h)
            if item['prefix_length']<=1888: return item
            if not h: raise ValueError('Prompt exceeds the tested context budget.')
            h=h[2:]
    ids=[f'SDP-{n:02d}' for n in range(1,21)]
    constraint=category_processor([tokenizer.encode(s,add_special_tokens=False) for s in ids],tokenizer.bos_token_id,eos)
    def generate(language,row,turn,history=None):
        item=load_item(row,turn,history,generation=True);n=item['prefix_length']
        item['input_ids']=item['input_ids'][:n];item['labels']=item['labels'][:n]
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            values,_=engine.embeddings(language,item,context_token)
            output=language.generate(inputs_embeds=values,attention_mask=torch.ones(values.shape[:2],device='cuda',dtype=torch.long),
                max_new_tokens=12 if turn==-1 else 64 if turn==4 else 96,logits_processor=[constraint] if turn==-1 else None,
                do_sample=False,use_cache=True,bos_token_id=tokenizer.bos_token_id,eos_token_id=eos,pad_token_id=tokenizer.eos_token_id)
            return tokenizer.decode(output[0],skip_special_tokens=True).strip()
    def conversation(language,row):
        history=[];turns=[]
        for turn in range(5):
            text=generate(language,row,turn,history);q=row['messages'][2*turn]['content'].replace('<video>\n','')
            turns.append(dict(question=q,answer=text))
            history.extend([dict(role='user',content=q),dict(role='assistant',content=text)])
        return dict(video_id=row['video_id'],reference_category=row['class_id'],turns=turns,
            time_prediction=parse_interval(turns[4]['answer'],row['clip_duration_seconds']))
    def quality(language,examples,token,step):
        language.eval();predictions=[];dialogues=[]
        for num,row in enumerate(data['validation'],1):
            engine.progress('V7 validation: independent category and timestamps',optimizer_step=step,video=row['video_id'],video_index=num,videos=len(data['validation']))
            category=generate(language,row,-1);text=generate(language,row,4)
            timing=parse_interval(text,row['clip_duration_seconds']);target=row['bounded_interval_seconds']
            predictions.append(dict(video_id=row['video_id'],has_violation=row['has_violation'],reference_category=row['class_id'],
                predicted_category=category if category in ids else None,category_output=category,time_output=text,time_prediction=timing,
                reference_interval=target,temporal_iou=interval_iou(timing['interval'],target) if timing['valid'] else 0.,
                full_clip_iou=interval_iou([0,row['clip_duration_seconds']],target)))
        for row in data['validation']:
            if not row['has_violation']:
                engine.progress('V7 validation: free-running normal dialogue',optimizer_step=step,video=row['video_id'])
                dialogues.append(conversation(language,row))
        previous=read(OUT/'validation_step_0000.json') if step else None
        result=dict(**extended_metrics(predictions,dialogues,previous),predictions=predictions,normal_dialogues=dialogues,
            reference_history_supplied=False,generated_history=True,constrained_category_format_only=True,
            scope='Same 15 fixed development-validation clips; not an independent test.',production_approved=False)
        save_json(OUT/f'validation_step_{step:04d}.json',result);language.train();return result
    original=engine.language_only
    def initialize(m):
        language=original(m,target_modules=design['lora_targets'])
        status=set_peft_model_state_dict(language,load_file(str(INITIAL_ADAPTER/'adapter_model.safetensors')))
        if status.unexpected_keys or any('lora_' in key for key in status.missing_keys):
            raise ValueError('Incomplete or unexpected initial adapter weights.')
        return language
    engine.language_only=initialize;engine.load_example=load_item
    if args.stage=='rollouts':
        language=initialize(model);del model;gc.collect();torch.cuda.empty_cache();language.eval()
        sources=repair_sources(data['train']);result={}
        for num,row in enumerate(sources,1):
            engine.progress('Generating V6 histories from training clips only',video=row['video_id'],video_index=num,videos=len(sources))
            history=[]
            for turn in range(4):
                answer=generate(language,row,turn,history);q=row['messages'][2*turn]['content'].replace('<video>\n','')
                if not answer: raise ValueError('Empty model history; do not train on incomplete rollouts.')
                history.extend([dict(role='user',content=q),dict(role='assistant',content=answer)])
            result[row['id']]=dict(video_id=row['video_id'],source_sha256=row['source_video_sha256'],history=history)
        output=dict(passed=True,adapter_sha256=summary['initial_adapter_sha256'],split='train',generated_history=True,
            reference_answers_supplied=False,records=result)
        validate_rollouts(output,data['train'],summary['initial_adapter_sha256'])
        save_json(OUT/'rollouts_result.json',output);seal_rollouts(summary,data);return
    if args.stage=='evaluate':
        if not read(OUT/'train_result.json').get('passed'): raise ValueError('Finish V7 training before evaluation.')
        language=initialize(model);del model;gc.collect();torch.cuda.empty_cache()
        set_peft_model_state_dict(language,load_file(str(STORAGE/'adapter/adapter_model.safetensors')))
        selected_step=read(STORAGE/'adapter/training_metadata.json')['optimizer_step']
        final=quality(language,[],context_token,selected_step)
        language.eval();dialogues=[]
        for row in [r for r in data['validation'] if not r['has_violation']]+[r for r in data['validation'] if r['has_violation']][:4]:
            engine.progress('V7 comparison: free-running multi-turn dialogue',video=row['video_id'])
            dialogues.append(conversation(language,row))
        save_json(OUT/'generated_dialogues_v7.json',dict(conversations=dialogues,generated_history=True,reference_answers_supplied=False))
        baseline=read(OUT/'validation_step_0000.json')
        false_alarms_reduced=(final['normal_category_false_positives']<baseline['normal_category_false_positives'] or
            final['normal_timestamp_false_events']<baseline['normal_timestamp_false_events'] or
            final['generated_history_normal_timestamp_correct']>baseline['generated_history_normal_timestamp_correct'])
        save_json(OUT/'evaluation.json',dict(technical_checks_passed=True,baseline_name='V6',baseline=baseline,candidate=final,
            false_alarms_reduced=false_alarms_reduced,non_regression_passed=final['non_regression_passed'],
            selection_score_improved=final['score']>baseline['score'],selected_optimizer_step=selected_step,
            production_approved=False,review_required=True,test_used=False,new_training_sources_added=False,
            next_step='Review normal-driving and event dialogues; retain V6 if normal improvement costs event recognition.',
            runtime_temporal_metadata_integration_required=True))
        engine.progress('V7 comparison complete',production_approved=False,false_alarms_reduced=false_alarms_reduced)
        return
    if args.stage=='pilot':
        # Exercise the longest newly generated contexts before the full run.
        # Only new history variants need rescanning; unchanged clean prompts
        # already passed the V6 context audit and backward memory test.
        candidates={}
        for row,turn in planned:
            if row['_history_mode']=='generated':
                candidates.setdefault((row['id'],turn),(row,turn))
        ranked=sorted(candidates.values(),key=lambda p:len(load_item(*p)['input_ids']),reverse=True)
        plan=planned[:8]+ranked[:8]
        if len(plan)<16: raise ValueError('The memory pilot needs sixteen examples.')
        save_json(OUT/'prompt_budget_audit.json',dict(generated_source_tasks=len(ranked),
            max_generated_sequence_tokens=max(len(load_item(*p)['input_ids']) for p in ranked),
            prefix_budget=1888,total_budget=2048,gpu_allocations_for_audit=False))
        validation=[next(r for r in data['validation'] if not r['has_violation']),next(r for r in data['validation'] if r['has_violation'])]
        engine.training_examples=lambda _:plan;engine.validation_examples=lambda rs:[(r,t) for r in rs for t in (-1,4)]
        engine.quality_hook=None;steps=4;interval=4
    else:
        engine.training_examples=lambda _:planned;engine.validation_examples=lambda rs:[(r,t) for r in rs for t in TASKS]
        engine.quality_hook=quality;steps=STEPS;interval=STEPS;validation=data['validation']
    original_evaluate=engine.evaluate
    def evaluate(language,examples,token):
        engine.progress('Measuring V7 validation token loss',phase=args.stage,examples=len(examples))
        return original_evaluate(language,examples,token)
    engine.evaluate=evaluate
    engine.train(SimpleNamespace(stage=args.stage,max_steps=steps,accumulation=4,learning_rate=summary['learning_rate'],
        shuffle_examples=False,eval_every=interval,checkpoint_every=8,early_stopping_patience=0),model,tokenizer,data['train'],validation)
    p=OUT/(args.stage+'_result.json');result=read(p)
    result.update(initial_adapter_sha256=summary['initial_adapter_sha256'],generated_history_training=True,temporal_text_supervision=True,production_approved=False)
    save_json(p,result)


if __name__=='__main__':main()
