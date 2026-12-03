#!/usr/bin/env python3
"""Provisional 8B development pilot: visible categories, balanced negatives, no reference history."""
import argparse
import collections
import copy
import hashlib
import json
import os
import random
from pathlib import Path
from types import SimpleNamespace

import finetune_sama_8b as engine
from finetune_8b_v2_pilot import OUT as SPLITS,OLD_STORAGE,build_item,category_menu
from finetune_8b_v3 import category_processor
from resume_work import GPU_UUID,SDP
from test_sama_videos import save_json

OUT=SDP/'SDP-sama/multiturn_8b_v4'
STORAGE=Path('/media/basit/Backup Plus/SDP-training/SAMA_8B_SHAHEEN_V4')
EXCLUDED_CAUSES={'SDP-02','SDP-08'}
SEED=20261201


def read(path):return json.loads(path.read_text())


def file_hash(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def schedule(classification,natural,steps):
    if not classification or not natural:raise ValueError('Both category and curated scene targets are required.')
    rng=random.Random(SEED);first=list(classification);rng.shuffle(first)
    groups=collections.defaultdict(list)
    for row in classification:groups[row['class_id']].append(row)
    normal=[key for key in sorted(groups) if int(key[-2:])>=18]
    positive=[key for key in sorted(groups) if int(key[-2:])<18]
    if not normal or not positive:raise ValueError('Normal and event categories are both required.')
    natural_normal=[row for row in natural if int(row['class_id'][-2:])>=18]
    natural_positive=[row for row in natural if int(row['class_id'][-2:])<18]
    if not natural_normal or not natural_positive:raise ValueError('Curated scenes need normal and event clips.')
    result=[];direct=0
    for step in range(steps):
        for _ in range(3):
            if direct<len(first):row=first[direct]
            else:
                key=rng.choice(normal if rng.random()<.35 else positive);row=rng.choice(groups[key])
            result.append((row,-1));direct+=1
        pool=natural_normal if step%2==0 else natural_positive
        row=pool[(step//2)%len(pool)]
        result.append((row,1 if step%3==0 else 0))
    if len(first)>steps*3:raise ValueError('Schedule cannot expose every category source.')
    return result


def coverage(examples,steps):
    exposed=examples[:steps*4]
    return dict(optimizer_steps=steps,supervised_examples=len(exposed),
        unique_sources=len({row['id'] for row,_ in exposed}),
        direct_classification_sources=len({row['id'] for row,turn in exposed if turn==-1}),
        curated_scene_sources=len({row['id'] for row,turn in exposed if turn!=-1}),
        normal_examples=sum(int(row['class_id'][-2:])>=18 for row,_ in exposed))


def metrics(predictions):
    visible=[p for p in predictions if p['reference'] not in EXCLUDED_CAUSES]
    normal=[p for p in visible if int(p['reference'][-2:])>=18]
    correct=sum(p['predicted']==p['reference'] for p in predictions)
    visible_correct=sum(p['predicted']==p['reference'] for p in visible)
    fp=sum(int(p['predicted'][-2:])<18 for p in normal)
    return dict(score=visible_correct/len(visible)-.25*fp/max(1,len(normal)),
        correct=correct,videos=len(predictions),visible_category_correct=visible_correct,visible_category_videos=len(visible),
        normal_false_positives=fp,normal_videos=len(normal),distinct_predictions=len({p['predicted'] for p in predictions}),
        output_format_constrained=True,predictions=predictions)


def prepare(steps=96):
    source={split:[json.loads(line) for line in (SPLITS/(split+'.jsonl')).read_text().splitlines() if line.strip()]
        for split in ['train','validation']}
    observations=read(OUT/'visual_review/observations.json')['records']
    curated={''.join(row['video_id'].split()):row for row in observations}
    training=[];excluded=[]
    for original in source['train']:
        row=copy.deepcopy(original);observation=curated.get(''.join(row['video_id'].split()))
        if row['class_id'] in EXCLUDED_CAUSES:
            excluded.append(dict(video_id=row['video_id'],reason='Cause/condition needs visible evidence or attributed source context.'));continue
        # Only supplied class IDs and our explicitly provisional scene/actor observations are targets.
        for message in row['messages']:
            if message['role']=='assistant':message['content']=''
        row['category_training_eligible']=not observation or observation['category_training_eligible']
        row['curated_scene_available']=bool(observation)
        if observation:
            if observation['source_sha256']!=row['source_video_sha256']:raise ValueError('Curated source changed.')
            if observation['human_verified']:raise ValueError('This pilot must not claim human verification.')
            row['messages'][1]['content']=observation['scene'];row['messages'][3]['content']=observation['actor']
            row['scene_annotation_origin']='assistant_sampled_frame_inspection'
            if not row['category_training_eligible']:
                excluded.append(dict(video_id=row['video_id'],reason=observation['category_exclusion_reason']))
        training.append(row)
    training_hashes={row['source_video_sha256'] for row in training}
    if training_hashes&{row['source_video_sha256'] for row in source['validation']}:raise ValueError('Source leakage.')
    for row in training+source['validation']:
        if file_hash(row['video'])!=row['source_video_sha256']:raise ValueError('Video bytes changed: '+row['video_id'])
    classification=[row for row in training if row['category_training_eligible']]
    natural=[row for row in training if row['curated_scene_available']]
    planned=schedule(classification,natural,steps)
    required={(row['id'],2) for row in classification+source['validation']}
    required|={(row['id'],turn) for row in natural for turn in [0,1]}
    if any(not (OLD_STORAGE/'features'/(name+f'.turn{turn}.pt')).is_file() for name,turn in required):
        raise ValueError('A required original question-conditioned visual cache is missing.')
    design=dict(experiment='SAMA-8B provisional visible-category and scene pilot v4',
        scope='Development experiment using supplied labels and AI-assisted sampled-frame observations; not verified ground truth.',
        initialization='Original SAMA-8B, no earlier adapter initialization',seed=SEED,
        training_sources=len(training),category_training_sources=len(classification),curated_scene_sources=len(natural),
        validation_sources=len(source['validation']),excluded_categories=sorted(EXCLUDED_CAUSES),excluded_targets=excluded,
        human_verified_scene_annotations=0,reference_history_used=False,original_scene_answers_used=False,
        original_annotations_modified=False,production_reviews_modified=False,
        source_train_sha256=file_hash(SPLITS/'train.jsonl'),source_validation_sha256=file_hash(SPLITS/'validation.jsonl'),
        observations_sha256=file_hash(OUT/'visual_review/observations.json'),menu_sha256=hashlib.sha256(category_menu().encode()).hexdigest(),
        optimizer_steps=steps,accumulation=4,learning_rate=3e-5,shuffle_examples=False,
        eval_every=32,checkpoint_every=8,early_stopping_patience=2,
        normal_resampling_probability_after_coverage=.35,lora_targets=['wqkv','wo','w1','w2','w3'],
        visual_cache_recipe=engine.RECIPE,first_validation_coverage=coverage(planned,min(32,steps)),
        classification_counts=dict(collections.Counter(row['class_id'] for row in classification)),
        selection='Visible-category validation fraction minus 0.25 times normal false-positive fraction; loss breaks ties. Full 15-video agreement is also reported.',
        validation_is_independent_test=False,old_14_video_test_used=False,automatic_event_timing_trained=False,
        normal_use_approved=False)
    OUT.mkdir(exist_ok=True)
    if (OUT/'data_summary.json').exists() and read(OUT/'data_summary.json')!=design:
        raise ValueError('The saved v4 experiment design differs; use a new experiment folder.')
    save_json(OUT/'data_summary.json',design)
    for split,rows in [('train',training),('validation',source['validation'])]:
        path=OUT/(split+'.jsonl');path.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))
    return training,source['validation'],planned,design


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=['prepare','train'],required=True)
    parser.add_argument('--steps',type=int,default=96);args=parser.parse_args()
    training,validation,planned,design=prepare(args.steps)
    if args.stage=='prepare':
        print(json.dumps({key:design[key] for key in ['training_sources','category_training_sources','curated_scene_sources','validation_sources','first_validation_coverage','scope']},indent=2));return
    import torch
    from run_sama import load_runtime,parse_args
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID or torch.cuda.device_count()!=1:raise ValueError('Physical GPU 1 only.')
    torch.set_num_threads(2);random.seed(SEED);torch.manual_seed(SEED)
    STORAGE.mkdir(parents=True,exist_ok=True);engine.ROOT=OUT;engine.STORAGE=STORAGE
    engine.progress('Loading original 8B for provisional v4 pilot')
    engine.release_cache((OLD_STORAGE/'features').glob('*.pt'))
    model,tokenizer=load_runtime(parse_args(['--model',str(engine.MODEL),'--load-in-4bit','--max-new-tokens','96']))
    metadata=SimpleNamespace(template=copy.deepcopy(model.template),patch_token=model.patch_token,bot_name=model.bot_name)
    menu=category_menu();eos=tokenizer.encode(metadata.template['SUFFIX'],add_special_tokens=False)[0]
    valid_answers=[tokenizer.encode(f'SDP-{i:02d}',add_special_tokens=False) for i in range(1,21)]
    def load_item(row,turn):
        original=2 if turn==-1 else turn
        item=torch.load(OLD_STORAGE/'features'/(row['id']+f'.turn{original}.pt'),map_location='cpu')
        if (item['source_sha256']!=row['source_video_sha256'] or item['recipe']!=engine.RECIPE or
                item['question']!=row['messages'][2*original]['content'].replace('<video>\n','')):raise ValueError('Stale visual cache.')
        return build_item(metadata,tokenizer,row,turn,item['visual'],menu,history_override=[])
    def quality(language,examples,context_token,step):
        language.eval();predictions=[]
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            for row,_ in examples:
                item=load_item(row,-1);n=item['prefix_length'];item['input_ids']=item['input_ids'][:n];item['labels']=item['labels'][:n]
                values,_=engine.embeddings(language,item,context_token)
                generated=language.generate(inputs_embeds=values,attention_mask=torch.ones(values.shape[:2],device='cuda',dtype=torch.long),
                    max_new_tokens=max(map(len,valid_answers))+2,do_sample=False,use_cache=True,bos_token_id=tokenizer.bos_token_id,
                    eos_token_id=eos,pad_token_id=tokenizer.eos_token_id,logits_processor=[category_processor(valid_answers,tokenizer.bos_token_id,eos)])
                answer=tokenizer.decode(generated[0],skip_special_tokens=True).strip()
                if answer not in {f'SDP-{i:02d}' for i in range(1,21)}:raise ValueError('Invalid constrained output.')
                predictions.append(dict(video_id=row['video_id'],reference=row['class_id'],predicted=answer))
                del values,generated
        result=metrics(predictions);save_json(OUT/f'validation_step_{step:04d}.json',result);language.train();return result
    original_language_only=engine.language_only
    engine.language_only=lambda model:original_language_only(model,target_modules=design['lora_targets'])
    engine.load_example=load_item;engine.training_examples=lambda _:planned
    engine.validation_examples=lambda rows:[(row,-1) for row in rows];engine.quality_hook=quality
    engine.train(SimpleNamespace(stage='train',max_steps=args.steps,accumulation=4,learning_rate=design['learning_rate'],
        shuffle_examples=False,eval_every=32,checkpoint_every=8,early_stopping_patience=2),model,tokenizer,training,validation)
    result=read(OUT/'train_result.json');selected=read(STORAGE/'adapter/training_metadata.json')['optimizer_step']
    result.update(selected_optimizer_step=selected,provisional_annotations=True,normal_use_approved=False,old_test_used=False)
    save_json(OUT/'train_result.json',result)
    save_json(OUT/'training_coverage.json',dict(selected_checkpoint=coverage(planned,selected),
        executed_training=coverage(planned,result['optimizer_steps']),category_sources_available=design['category_training_sources']))


if __name__=='__main__':main()
