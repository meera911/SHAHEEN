#!/usr/bin/env python3
"""Resumable, source-covering SAMA-8B adapter experiment, preserving the fresh test split."""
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
from finetune_8b_v2_pilot import OUT as SPLITS, OLD_STORAGE, build_item, category_menu
from resume_work import GPU_UUID, SDP
from test_sama_videos import save_json

OUT=SDP/'SDP-sama/multiturn_8b_v3'
STORAGE=Path('/media/basit/Backup Plus/SDP-training/SAMA_8B_SHAHEEN_V3')


def schedule(rows,steps):
    rng=random.Random(20261203)
    first=list(rows);rng.shuffle(first)
    groups=collections.defaultdict(list)
    for row in rows:groups[row['class_id']].append(row)
    for values in groups.values():rng.shuffle(values)
    category_round=[];counts=collections.Counter();result=[];index=0
    for step in range(steps):
        for micro in range(3):
            if index<len(first):row=first[index]
            else:
                if not category_round:
                    category_round=list(sorted(groups));rng.shuffle(category_round)
                key=category_round.pop();row=groups[key][counts[key]%len(groups[key])];counts[key]+=1
            result.append((row,-1));index+=1
        row=rows[step%len(rows)]
        result.append((row,0 if step%2==0 else rng.choice([1,2,3])))
    return result


def allowed_category_tokens(sequence,answers,bos,eos):
    tokens=list(sequence)
    if tokens and tokens[0]==bos:tokens=tokens[1:]
    allowed=set()
    for answer in answers:
        if answer[:len(tokens)]==tokens:
            allowed.add(answer[len(tokens)] if len(tokens)<len(answer) else eos)
    if not allowed:raise ValueError('Constrained category output left the valid token tree.')
    return sorted(allowed)


def category_processor(answers,bos,eos):
    import torch
    from transformers import LogitsProcessor
    class CategoryConstraint(LogitsProcessor):
        def __call__(self,input_ids,scores):
            # inputs_embeds generation starts with zero token IDs in transformers 4.42.
            # Its built-in prefix processor reshapes that empty tensor incorrectly.
            masked=torch.full_like(scores,-torch.inf)
            for index,sequence in enumerate(input_ids):
                allowed=allowed_category_tokens(sequence.tolist(),answers,bos,eos)
                masked[index,allowed]=scores[index,allowed]
            return masked
    return CategoryConstraint()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=128)
    args=parser.parse_args()
    import torch
    from run_sama import load_runtime,parse_args
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID or torch.cuda.device_count()!=1:
        raise ValueError('Only physical GPU 1 may be visible.')
    random.seed(20261203);torch.manual_seed(20261203)
    OUT.mkdir(exist_ok=True);STORAGE.mkdir(parents=True,exist_ok=True)
    training=[json.loads(line) for line in (SPLITS/'train.jsonl').read_text().splitlines()]
    validation=[json.loads(line) for line in (SPLITS/'validation.jsonl').read_text().splitlines()]
    assert not {r['source_video_sha256'] for r in training}&{r['source_video_sha256'] for r in validation}
    planned=schedule(training,args.steps)
    if {r['id'] for r in training}!={r['id'] for r,t in planned if t==-1}:
        raise ValueError('This experiment must expose every training source directly.')
    design=dict(initialization='Original SAMA-8B weights; no v1/v2 adapter initialization',training_videos=len(training),
        validation_videos=len(validation),optimizer_steps=args.steps,classification_samples=sum(t==-1 for _,t in planned),
        natural_dialogue_samples=sum(t!=-1 for _,t in planned),all_training_sources_scheduled=True,
        class_counts=dict(collections.Counter(r['class_id'] for r,t in planned if t==-1)),
        original_train_split_sha256=hashlib.sha256((SPLITS/'train.jsonl').read_bytes()).hexdigest(),
        original_validation_split_sha256=hashlib.sha256((SPLITS/'validation.jsonl').read_bytes()).hexdigest(),
        fresh_test_used_for_training_or_selection=False,lora_targets=['wqkv','wo','w1','w2','w3'],
        validation='Constrained category-ID generation. This guarantees formatting, not correct recognition. Same constraint for base and adapter.',
        selection='Correct category fraction minus 0.25 times normal-driving false-positive fraction; NLL breaks ties.',
        deployment_approved=False,temporal_localization_trained=False)
    old=OUT/'data_summary.json'
    if old.exists() and json.loads(old.read_text())!=design:
        raise ValueError('Existing experiment design differs; do not silently reuse checkpoints.')
    save_json(old,design)
    menu=category_menu();engine.ROOT=OUT;engine.STORAGE=STORAGE
    engine.progress('Loading original 8B for source-covering training')
    engine.release_cache((OLD_STORAGE/'features').glob('*.pt'))
    model,tokenizer=load_runtime(parse_args(['--model',str(engine.MODEL),'--load-in-4bit','--max-new-tokens','80']))
    metadata=SimpleNamespace(template=copy.deepcopy(model.template),patch_token=model.patch_token,bot_name=model.bot_name)
    endings=tokenizer.encode(metadata.template['SUFFIX'],add_special_tokens=False)
    eos=endings[0]
    answers=[tokenizer.encode(f'SDP-{i:02d}',add_special_tokens=False) for i in range(1,21)]
    def load_item(row,turn):
        original=2 if turn==-1 else turn
        item=torch.load(OLD_STORAGE/'features'/(row['id']+f'.turn{original}.pt'),map_location='cpu')
        assert item['source_sha256']==row['source_video_sha256'] and item['recipe']==engine.RECIPE
        assert item['question']==row['messages'][2*original]['content'].replace('<video>\n','')
        # Deterministic history dropout reduces reliance on earlier reference answers.
        drop=turn>0 and int(hashlib.sha256((row['id']+str(turn)).encode()).hexdigest()[:8],16)%2==0
        return build_item(metadata,tokenizer,row,turn,item['visual'],menu,history_override=[] if drop else None)
    def quality(language,examples,context_token,step):
        language.eval();predictions=[]
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            for row,turn in examples:
                item=load_item(row,turn);n=item['prefix_length'];item['input_ids']=item['input_ids'][:n];item['labels']=item['labels'][:n]
                values,_=engine.embeddings(language,item,context_token)
                generated=language.generate(inputs_embeds=values,attention_mask=torch.ones(values.shape[:2],device='cuda',dtype=torch.long),
                    max_new_tokens=max(map(len,answers))+2,do_sample=False,use_cache=True,
                    bos_token_id=tokenizer.bos_token_id,eos_token_id=eos,pad_token_id=tokenizer.eos_token_id,
                    logits_processor=[category_processor(answers,tokenizer.bos_token_id,eos)])
                answer=tokenizer.decode(generated[0],skip_special_tokens=True).strip()
                if answer not in {f'SDP-{i:02d}' for i in range(1,21)}:raise ValueError('Invalid constrained answer: '+answer)
                predictions.append(dict(video_id=row['video_id'],reference=row['class_id'],predicted=answer))
                del values,generated
        normal=[p for p in predictions if int(p['reference'][-2:])>=18]
        correct=sum(p['reference']==p['predicted'] for p in predictions)
        false_positive=sum(int(p['predicted'][-2:])<18 for p in normal)
        result=dict(score=correct/len(predictions)-.25*false_positive/max(1,len(normal)),correct=correct,
            videos=len(predictions),normal_false_positives=false_positive,normal_videos=len(normal),
            output_format_constrained=True,distinct_predictions=len({p['predicted'] for p in predictions}),predictions=predictions)
        save_json(OUT/f'validation_step_{step:04d}.json',result);language.train();return result
    language_only=engine.language_only
    engine.language_only=lambda model:language_only(model,target_modules=design['lora_targets'])
    engine.load_example=load_item;engine.training_examples=lambda data:planned
    engine.validation_examples=lambda data:[(row,-1) for row in data];engine.quality_hook=quality
    engine.train(SimpleNamespace(stage='train',max_steps=args.steps,accumulation=4),model,tokenizer,training,validation)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        if OUT.exists():engine.progress('Failed',error=str(exc))
        raise
