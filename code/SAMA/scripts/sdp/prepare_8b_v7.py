#!/usr/bin/env python3
"""V7: balance normal/event supervision without adding or relabelling videos."""
import collections
import copy
import hashlib
import json
import random

import prepare_8b_v6 as v6
from prepare_8b_v6 import digest,read,rows
from test_sama_videos import save_json

OUT=v6.OUT.parent/'multiturn_8b_v7'
STORAGE=v6.STORAGE.parent/'SAMA_8B_SHAHEEN_V7'
INITIAL_ADAPTER=v6.STORAGE/'adapter'
STEPS=64
TASKS=(-1,0,2,4)


def repair_sources(records):
    normal=[r for r in records if not r['has_violation']]
    events=[]
    for category in (1,4,5,7,8):
        candidates=[r for r in records if r['class_id']==f'SDP-{category:02d}']
        if candidates: events.append(sorted(candidates,key=lambda r:r['id'])[0])
    return normal+events


def schedule(records,steps=STEPS):
    pools={flag:[r for r in records if r['has_violation']==flag] for flag in (False,True)}
    if not all(pools.values()): raise ValueError('Both normal and event training clips are required.')
    if steps//2<max(map(len,pools.values())): raise ValueError('Insufficient updates for balanced source/task coverage.')
    repair={r['id'] for r in repair_sources(records)};plan=[]
    shuffled={}
    for task in TASKS:
        for event,rs in pools.items():
            values=sorted(rs,key=lambda r:r['id'])
            random.Random(f'v7-balanced-{task}-{event}').shuffle(values)
            shuffled[task,event]=values
    for step in range(steps):
        for slot,task in enumerate(TASKS):
            event=bool((step+slot)%2)
            pool=shuffled[task,event];index=step//2
            row=copy.deepcopy(pool[index%len(pool)])
            # Repeated normal examples see independent, generated and clean contexts.
            # Each first-pass event source also retains category/scene/type/time supervision.
            mode=('independent','generated','reference')[index//len(pool)%3] if not event else (
                'generated' if row['id'] in repair else 'reference' if index%2 else 'independent')
            row['_history_mode']=mode if task in (2,4) else 'independent'
            plan.append((row,task))
    return plan


def coverage(plan,records):
    expected={(r['id'],t) for r in records for t in TASKS}
    seen={(r['id'],t) for r,t in plan}
    return dict(complete=expected<=seen,source_task_pairs_seen=len(expected&seen),source_task_pairs_available=len(expected),
        normal_examples=sum(not r['has_violation'] for r,_ in plan),event_examples=sum(r['has_violation'] for r,_ in plan),
        task_counts=dict(collections.Counter(str(t) for _,t in plan)),
        history_modes=dict(collections.Counter(r['_history_mode'] for r,t in plan if t in (2,4))))


def plan_digest(plan):
    payload=[(r['id'],t,r['_history_mode']) for r,t in plan]
    return hashlib.sha256(json.dumps(payload,separators=(',',':')).encode()).hexdigest()


def validate_rollouts(value,records,adapter_sha):
    selected={r['id']:r for r in repair_sources(records)}
    if (value.get('adapter_sha256')!=adapter_sha or value.get('reference_answers_supplied') is not False or
        value.get('split')!='train' or value.get('generated_history') is not True):
        raise ValueError('Repair histories must come from V6 training videos without reference answers.')
    if set(value['records'])!=set(selected): raise ValueError('Unexpected repair history sources.')
    for key,item in value['records'].items():
        row=selected[key]
        if item['source_sha256']!=row['source_video_sha256'] or len(item['history'])!=8:
            raise ValueError('Incomplete repair dialogue or changed source.')
        for turn in range(4):
            q,a=item['history'][2*turn:2*turn+2]
            if (q!={'role':'user','content':row['messages'][2*turn]['content'].replace('<video>\n','')} or
                a.get('role')!='assistant' or not isinstance(a.get('content'),str) or not a['content'].strip()):
                raise ValueError('Malformed generated training history.')
    return value['records']


def preflight(root=OUT,verify_videos=False,require_rollouts=False):
    _,data,_,_=v6.preflight(verify_videos=verify_videos)
    summary=read(root/'data_summary.json')
    if summary['schema']!='sama-8b-v7-balanced-history-repair': raise ValueError('Unexpected V7 schema.')
    for path,expected in summary['input_sha256'].items():
        if digest(path)!=expected: raise ValueError('V7 input changed: '+path)
    for split,rs in data.items():
        if digest(root/(split+'.jsonl'))!=summary['prepared_sha256'][split]: raise ValueError('V7 prepared data changed.')
        if rows(root/(split+'.jsonl'))!=rs: raise ValueError('V7 must retain the exact V6 sources and labels.')
    plan=schedule(data['train']);cov=coverage(plan,data['train'])
    if not cov['complete'] or plan_digest(plan)!=summary['plan_sha256']: raise ValueError('V7 task coverage or schedule changed.')
    if require_rollouts:
        validate_rollouts(read(root/'rollouts_result.json'),data['train'],summary['initial_adapter_sha256'])
    return summary,data,plan,cov


def main():
    _,data,_,_=v6.preflight(verify_videos=True)
    if not read(v6.OUT/'evaluation.json')['technical_checks_passed']: raise ValueError('V6 comparison is required.')
    OUT.mkdir(exist_ok=True);fingerprints={}
    for split in ('train','validation'):
        text=(v6.OUT/(split+'.jsonl')).read_text();path=OUT/(split+'.jsonl')
        if path.exists() and path.read_text()!=text: raise ValueError('Existing V7 data differs.')
        path.write_text(text);fingerprints[split]=digest(path)
    sources=[v6.OUT/'data_summary.json',v6.OUT/'pilot_design.json',v6.OUT/'train_result.json',v6.OUT/'evaluation.json',
             INITIAL_ADAPTER/'adapter_config.json',INITIAL_ADAPTER/'adapter_model.safetensors']
    plan=schedule(data['train']);cov=coverage(plan,data['train'])
    summary=dict(schema='sama-8b-v7-balanced-history-repair',input_sha256={str(p):digest(p) for p in sources},
        prepared_sha256=fingerprints,initial_adapter_sha256=digest(INITIAL_ADAPTER/'adapter_model.safetensors'),
        training_sources=len(data['train']),normal_training_sources=sum(not r['has_violation'] for r in data['train']),
        validation_sources=len(data['validation']),optimizer_steps=STEPS,learning_rate=1e-5,
        natural_turns_supervised=[0,2,4],classification_supervised=True,coverage=cov,plan_sha256=plan_digest(plan),
        training_normal_fraction=.5,repair_history_training_ids=[r['video_id'] for r in repair_sources(data['train'])],
        reference_history_in_generation=False,reference_answers_in_rollout_inputs=False,
        category_or_timestamp_labels_changed=False,original_files_modified=False,new_training_videos_added=False,
        test_used=False,development_used=False,production_approved=False,
        purpose='Reduce normal-driving false alarms and recover from model-generated mistaken dialogue while retaining event recognition.',
        limitations=['Only five unique normal training videos and two normal validation videos.',
                    'Repeated validation is development feedback, not independent reliability evidence.',
                    'Clean source QA is supplied ground truth, not independently audited for visual readability.'])
    summary=json.loads(json.dumps(summary));path=OUT/'data_summary.json'
    if path.exists() and read(path)!=summary: raise ValueError('V7 design differs; use a new version.')
    save_json(path,summary);preflight()
    print(json.dumps(dict(ready=True,train=32,validation=15,coverage=cov,repair_dialogues=len(repair_sources(data['train']))),indent=2))


if __name__=='__main__':main()
