#!/usr/bin/env python3
"""A bounded fresh-8B pilot emphasizing direct visual labels and normal driving."""
import argparse
import collections
import copy
import json
import os
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import finetune_sama_8b as engine
from resume_work import GPU_UUID, SDP
from test_sama_videos import save_json

OUT=SDP/'SDP-sama/multiturn_8b_v2'
OLD_STORAGE=engine.STORAGE
STORAGE=Path('/media/basit/Backup Plus/SDP-training/SAMA_8B_SHAHEEN_V2')


def category_menu():
    sys.path.insert(0,str(SDP/'SAMA/cctvgpt'))
    from regulations import worksheet, normalize
    categories={}
    for row in json.loads((SDP/'SDP-sama/dataset.json').read_text())['videos']:
        key='SDP-'+row['video_id'].split('.')[0].strip().zfill(2)
        name=row['reference']['violation_type'].strip()
        if key in categories and normalize(categories[key])!=normalize(name):
            raise ValueError('Conflicting source category: '+key)
        categories[key]=name
    supplied={normalize(row[0]) for row in worksheet(SDP/'Annotations/Violations.xlsx')[1:] if row[0]}
    if len(categories)!=20 or supplied!={normalize(name) for name in categories.values()}:
        raise ValueError('The supplied catalog must match all 20 source categories.')
    return '\n'.join(key+': '+categories[key] for key in sorted(categories))


def schedule(data, updates):
    groups=collections.defaultdict(list)
    for row in data:groups[row['class_id']].append(row)
    positive=sorted(k for k in groups if int(k[-2:])<18)
    normal=sorted(k for k in groups if int(k[-2:])>=18)
    rng=random.Random(20261201)
    result=[]
    for _ in range(updates*4):
        category=rng.choice(normal if rng.random()<.25 else positive)
        row=rng.choice(groups[category]);chance=rng.random()
        # -1 is classification without earlier reference answers in the prompt.
        turn=-1 if chance<.5 else 0 if chance<.75 else rng.choice([1,2,3])
        result.append((row,turn))
    return result


def build_item(metadata, tokenizer, row, turn, visual, menu, history_override=None):
    import torch
    classification=turn==-1
    question=row['messages'][4 if classification else 2*turn]['content'].replace('<video>\n','')
    if classification:
        question=('Select the supported category visible in the video. Use a normal-driving category when appropriate. '
            'Reply with its category ID only, for example SDP-01.\nSupported categories:\n'+menu+'\n'+question)
        history=[];answer=row['class_id']
    else:
        history=row['messages'][:2*turn];answer=row['messages'][2*turn+1]['content']
        if history_override is not None:history=history_override
    context=('<img>'+'<IMG_CONTEXT>'*metadata.patch_token+'</img>\n')*5
    context+='<IMG_CONTEXT>'*(len(visual)-5*metadata.patch_token)+'\n'
    target=tokenizer.encode(answer+metadata.template.get('SUFFIX',''),add_special_tokens=False)
    while True:
        past=''
        for message in history:
            if message['role']=='user':
                past+=metadata.template['INSTRUCTION'].format(input=message['content'].replace('<video>\n',''),round=1,bot_name=metadata.bot_name)
            else:past+=message['content']+metadata.template.get('SUFFIX','')+metadata.template.get('SEP','\n')
        prefix=past+metadata.template['INSTRUCTION'].format(input=context+question,round=1,bot_name=metadata.bot_name)
        prefix_ids=tokenizer.encode(prefix)
        if len(prefix_ids)+max(80,len(target))<=2048:break
        if not history:raise ValueError('The supported-category menu exceeds the tested context budget.')
        history=history[2:]
    ids=torch.tensor(prefix_ids+target,dtype=torch.long)
    labels=ids.clone();labels[:len(prefix_ids)]=-100
    return dict(input_ids=ids,labels=labels,prefix_length=len(prefix_ids),visual=visual)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,default=24)
    args=parser.parse_args()
    import torch
    from run_sama import load_runtime,parse_args
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID or torch.cuda.device_count()!=1:
        raise ValueError('The v2 pilot requires physical GPU 1 only.')
    random.seed(20261201);torch.manual_seed(20261201)
    menu=category_menu()
    OUT.mkdir(exist_ok=True);STORAGE.mkdir(parents=True,exist_ok=True)
    engine.ROOT=OUT;engine.STORAGE=STORAGE
    engine.progress('Loading original 8B weights for the v2 pilot',initialization='Original checkpoint; v1 adapter is not loaded')
    engine.release_cache((OLD_STORAGE/'features').glob('*.pt'))
    model,tokenizer=load_runtime(parse_args(['--model',str(engine.MODEL),'--load-in-4bit','--max-new-tokens','80']))
    metadata=SimpleNamespace(template=copy.deepcopy(model.template),patch_token=model.patch_token,bot_name=model.bot_name)
    training,validation=engine.rows('train'),engine.rows('validation')
    context_token=model.img_context_token_id
    planned=schedule(training,args.steps)
    save_json(OUT/'pilot_design.json',dict(initialization='original SAMA-8B, no v1 adapter',optimizer_steps=args.steps,
        training_sources=len(training),validation_sources=len(validation),test_used=False,
        classification_samples=sum(t==-1 for _,t in planned),scene_samples=sum(t==0 for _,t in planned),
        normal_samples=sum(int(r['class_id'][-2:])>=18 for r,_ in planned),
        class_counts=dict(collections.Counter(r['class_id'] for r,_ in planned)),
        selection='Generated classification score, normal-driving false positives and invalid output rate; validation loss is secondary'))

    def load_item(row,turn):
        original_turn=2 if turn==-1 else turn
        path=OLD_STORAGE/'features'/(row['id']+f'.turn{original_turn}.pt')
        cached=torch.load(path,map_location='cpu')
        assert cached['source_sha256']==row['source_video_sha256']
        assert cached['recipe']==engine.RECIPE
        assert cached['question']==row['messages'][2*original_turn]['content'].replace('<video>\n','')
        return build_item(metadata,tokenizer,row,turn,cached['visual'],menu)

    def quality(language,examples,token,step):
        language.eval();predictions=[]
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            for row,turn in examples:
                item=load_item(row,turn);n=item['prefix_length']
                item['input_ids']=item['input_ids'][:n];item['labels']=item['labels'][:n]
                value,_=engine.embeddings(language,item,token)
                generated=language.generate(inputs_embeds=value,attention_mask=torch.ones(value.shape[:2],device='cuda',dtype=torch.long),
                    max_new_tokens=12,do_sample=False,use_cache=True,bos_token_id=tokenizer.bos_token_id,eos_token_id=model.gen_config.eos_token_id,
                    pad_token_id=tokenizer.eos_token_id)
                text=tokenizer.decode(generated[0],skip_special_tokens=True).strip()
                match=re.fullmatch(r'SDP[- ](\d{2})[.\s]*',text,re.I)
                predicted='SDP-'+match[1] if match and 1<=int(match[1])<=20 else None
                predictions.append(dict(video_id=row['video_id'],reference=row['class_id'],predicted=predicted,answer=text))
                del value,generated
        correct=sum(p['predicted']==p['reference'] for p in predictions)
        negatives=[p for p in predictions if int(p['reference'][-2:])>=18]
        false_positive=sum(p['predicted'] is not None and int(p['predicted'][-2:])<18 for p in negatives)
        invalid=sum(p['predicted'] is None for p in predictions)
        result=dict(score=correct/len(predictions)-.5*false_positive/max(1,len(negatives))-.25*invalid/len(predictions),
            correct=correct,videos=len(predictions),normal_videos=len(negatives),normal_false_positives=false_positive,
            invalid_outputs=invalid,distinct_predictions=len({p['predicted'] for p in predictions if p['predicted']}),
            predictions=predictions,scope='Small validation set; fresh test is not used for selection')
        save_json(OUT/f'validation_step_{step:04d}.json',result)
        language.train();return result

    engine.load_example=load_item
    engine.training_examples=lambda data:planned
    engine.validation_examples=lambda data:[(row,-1) for row in data]
    engine.quality_hook=quality
    engine.train(SimpleNamespace(stage='pilot',max_steps=args.steps,accumulation=4),model,tokenizer,training,validation)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        engine.progress('Failed',error=str(exc));raise
