#!/usr/bin/env python3
"""CPU-only preparation of broader, category-focused SAMA-8B research data."""
import argparse
from collections import Counter
import copy
import csv
import hashlib
import html
import io
import json
from pathlib import Path
import random
import re

SDP=Path(__file__).resolve().parents[3]
GROUND=SDP/'SDP-sama/temporal_groundtruth_v1'
OUT=SDP/'SDP-sama/multiturn_8b_v8'
ROLLOUTS=SDP/'SDP-sama/multiturn_8b_v7/rollouts_result.json'
RELEASE=SDP/'SDP-sama/multiturn_8b_v6/adapter_release.json'
FEATURES=Path('/media/basit/Backup Plus/SDP-training/SAMA_8B_SHAHEEN/features')
QUESTIONS=('What is the violation type, if any?', 'And the violation type?',
           'Which traffic violation, if any, occurs?')
TASKS=(-1,0,1,2)
CONTEXT_CATEGORIES={'SDP-02','SDP-08'}
SPLITS=('train','validation','test','development')


def read(path):return json.loads(Path(path).read_text())


def rows(path):return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def encoded(value):return (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode()


def jsonl(values):return ''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in values).encode()


def save_once(path,data):
    """Do not silently replace the inputs of a prepared experiment."""
    if path.exists():
        if path.read_bytes()!=data:raise ValueError('Prepared V8 file differs; use a new version: '+str(path))
        return
    temp=path.with_suffix(path.suffix+'.partial');temp.write_bytes(data);temp.replace(path)


def validate_splits(partitions):
    seen_ids={};seen_hashes={}
    for split in SPLITS:
        for row in partitions[split]:
            key=row['video_id'];sha=row['source_video_sha256']
            if key in seen_ids or sha in seen_hashes:raise ValueError('Duplicate or cross-split video source: '+key)
            seen_ids[key]=split;seen_hashes[sha]=split
            if row['split']!=split:raise ValueError('Original split membership changed.')
            category=row['class_id']
            if not re.fullmatch(r'SDP-(?:0[1-9]|1[0-9]|20)',category):raise ValueError('Unknown supplied category.')
            if category!=f"SDP-{int(key.split('.')[0]):02d}" or row['catalog']['class_id']!=category:
                raise ValueError('Video-prefix/catalog mapping changed.')
            if type(row['has_violation']) is not bool or row['has_violation']!=(int(category[-2:])<18):
                raise ValueError('Normal/event label conflicts with category.')
            if not row['video_available']:raise ValueError('Unavailable sources must not enter a fixed available split.')


def generated_histories(value,training,adapter_sha256):
    """Reuse only genuine old model histories from the fixed training split."""
    if (value.get('passed') is not True or value.get('split')!='train' or value.get('generated_history') is not True
            or value.get('reference_answers_supplied') is not False or value.get('adapter_sha256')!=adapter_sha256):
        raise ValueError('Histories need matching V6 model provenance and no reference answers.')
    available={r['source_video_sha256']:r for r in training};result={}
    for item in value['records'].values():
        sha=item['source_sha256'];row=available.get(sha)
        if row is None or sha in result or item['video_id']!=row['video_id']:
            raise ValueError('History source is duplicated or outside training.')
        history=item['history']
        if len(history)!=8:raise ValueError('Incomplete generated history.')
        for turn in range(4):
            question,answer=history[2*turn:2*turn+2]
            if (question!={'role':'user','content':row['messages'][2*turn]['content'].replace('<video>\n','')}
                    or answer.get('role')!='assistant' or not isinstance(answer.get('content'),str) or not answer['content'].strip()):
                raise ValueError('Malformed generated history or different source question.')
        # Only scene/actor turns precede the new type question. Never include the
        # source's old category answer, nor any supplied reference answer.
        result[sha]=dict(messages=copy.deepcopy(history[:4]),source='v6_generated_training_history',
            adapter_sha256=adapter_sha256,source_sha256=sha,reference_answers_supplied=False)
    return result


def make_row(source,split,history=None):
    catalog=source['catalog'];name=catalog['name_en'].strip()
    if not name:raise ValueError('A supplied category name is required.')
    if split!='train' and history is not None:raise ValueError('Training histories cannot enter evaluation.')
    answer=('The violation type is '+name+'.' if source['has_violation'] else
        'No traffic violation is apparent. The category is '+name+'.')
    messages=[m for question in QUESTIONS for m in [dict(role='user',content=question),dict(role='assistant',content=answer)]]
    result=dict(id='v8_'+source['source_video_sha256'][:20],video_id=source['video_id'],split=split,
        video=source['video'],source_video_sha256=source['source_video_sha256'],frame_count=source['frame_count'],fps=source['fps'],
        class_id=source['class_id'],has_violation=source['has_violation'],category_name=name,
        annotation_source='supplied_category_groundtruth',target_derivation='Numbered video prefix -> supplied catalog row; category-name supervision only.',
        visual_evidence_independently_confirmed=False,context_evidence_required=source['class_id'] in CONTEXT_CATEGORIES,
        messages=messages,training_history=copy.deepcopy(history),
        original_scene_actor_answers_used_as_targets=False,original_plate_answers_used_as_targets=False,
        automatic_timing_target=False,penalty_target=False)
    return result


def source_order(records,slot,epoch):
    if not records:raise ValueError('Empty training cohort.')
    normal=[r for r in records if not r['has_violation']];event=[r for r in records if r['has_violation']]
    rng=random.Random(f'v8-20261202-slot{slot}-epoch{epoch}')
    normal=sorted(normal,key=lambda r:r['id']);event=sorted(event,key=lambda r:r['id']);rng.shuffle(normal);rng.shuffle(event)
    n=len(records);m=len(normal)
    # Spread the five distinct normal sources through the entire coverage pass,
    # without repeating them to manufacture a 50% normal training distribution.
    offset=slot*max(1,n//max(1,4*m))
    positions={((2*j+1)*n//(2*m)+offset)%n for j in range(m)} if m else set()
    if len(positions)!=m:raise ValueError('Normal schedule positions collide.')
    a=iter(normal);b=iter(event)
    return [next(a) if i in positions else next(b) for i in range(n)]


def schedule(records,epochs=2):
    if type(epochs) is not int or epochs<1:raise ValueError('Positive whole coverage passes required.')
    plan=[];n=len(records)
    for epoch in range(epochs):
        orders=[source_order(records,slot,epoch) for slot in range(4)]
        for step in range(n):
            for slot,task in enumerate(TASKS):
                row=orders[slot][step]
                history='generated' if task==1 and row.get('training_history') else 'independent'
                plan.append(dict(optimizer_step=epoch*n+step+1,slot=slot,source_id=row['id'],task=task,history_mode=history))
    return plan


def coverage(records,plan,steps):
    by_id={r['id']:r for r in records};expected={(r['id'],t) for r in records for t in TASKS}
    exposed=[p for p in plan if p['optimizer_step']<=steps]
    seen=Counter((p['source_id'],p['task']) for p in exposed)
    if set(seen)-expected:raise ValueError('Unexpected schedule source or task.')
    return dict(steps=steps,examples=len(exposed),unique_sources=len({p['source_id'] for p in exposed}),
        required_source_task_pairs=len(expected),covered_source_task_pairs=len(set(seen)),complete=expected<=set(seen),
        normal_examples=sum(not by_id[p['source_id']]['has_violation'] for p in exposed),
        event_examples=sum(by_id[p['source_id']]['has_violation'] for p in exposed),
        task_examples=dict(Counter(str(p['task']) for p in exposed)),history_examples=dict(Counter(p['history_mode'] for p in exposed)))


def inference_input(row,task,history=None,history_source=None):
    """Explicit allowlist: no reference answers, source labels, or training history."""
    if task not in TASKS:raise ValueError('Unknown V8 task.')
    if history and history_source!='model_generated':raise ValueError('Evaluation accepts generated history only.')
    if history and task==-1:raise ValueError('Category-ID decoding is independent of dialogue history.')
    clean=[]
    for i,message in enumerate(history or []):
        role='user' if i%2==0 else 'assistant'
        if set(message)!={'role','content'} or message['role']!=role or not isinstance(message['content'],str):
            raise ValueError('Malformed model-generated conversation.')
        clean.append(dict(message))
    if len(clean)%2:raise ValueError('Generated history needs complete turns.')
    return dict(row=dict(id=row['id'],class_id='SDP-01',messages=[m for question in QUESTIONS for m in
        (dict(role='user',content=question),dict(role='assistant',content=''))]),task=task,history=clean)


def prepare(source=GROUND,output=OUT,rollout_path=ROLLOUTS,verify_videos=True):
    base=read(source/'data_summary.json');partitions={split:rows(source/(split+'.jsonl')) for split in SPLITS};validate_splits(partitions)
    if any(len(partitions[split])!=base['split_counts'][split] for split in SPLITS):
        raise ValueError('Original source split counts changed.')
    if {r['class_id'] for r in partitions['train']}!={r['class_id'] for rs in partitions.values() for r in rs}:
        raise ValueError('Training does not cover the supplied category set.')
    for path,expected in base['inputs_sha256'].items():
        if digest(path)!=expected:raise ValueError('Original annotation input changed: '+path)
    history=generated_histories(read(rollout_path),partitions['train'],read(RELEASE)['adapter_sha256'])
    prepared={split:[make_row(r,split,history.get(r['source_video_sha256']) if split=='train' else None)
        for r in partitions[split]] for split in ('train','validation')}
    if verify_videos:
        for values in prepared.values():
            for row in values:
                if digest(row['video'])!=row['source_video_sha256']:raise ValueError('Source video bytes changed: '+row['video_id'])
    plan=schedule(prepared['train']);first=coverage(prepared['train'],plan,len(prepared['train']))
    if not first['complete']:raise ValueError('First selection precedes source/task coverage.')
    context=[dict(split=split,video_id=r['video_id'],class_id=r['class_id'],source_video_sha256=r['source_video_sha256'],
        reason='Category may require external causal/condition evidence; visibility is not independently confirmed. Original label retained for research alignment.')
        for split,values in prepared.items() for r in values if r['context_evidence_required']]
    cache=[]
    for split,values in prepared.items():
        for row in values:
            for turn,question in enumerate(QUESTIONS):
                old=FEATURES/f"sama_{row['video_id'].replace('.','_')}.turn2.pt"
                cache.append(dict(source_id=row['id'],video_id=row['video_id'],split=split,turn=turn,question=question,
                    reuse_candidate=str(old) if turn==2 and old.is_file() else None,
                    native_feature_validation_required=True,new_cache_required=turn!=2 or not old.is_file()))
    guard={split:[dict(video_id=r['video_id'],source_video_sha256=r['source_video_sha256']) for r in partitions[split]] for split in SPLITS}
    omitted=[dict(video_id=r['video_id'],split=split,original_visual_qa_targets_omitted=4,
        plate_mentions_in_source=any(re.search(r'plate|لوحة',m['content'],re.I) for m in r['messages'] if m['role']=='assistant'))
        for split in ('train','validation') for r in partitions[split]]
    output.mkdir(exist_ok=True,parents=True)
    artifacts={'train.jsonl':jsonl(prepared['train']),'validation.jsonl':jsonl(prepared['validation']),
        'schedule.jsonl':jsonl(plan),'context_evidence_flags.jsonl':jsonl(context),'cache_plan.jsonl':jsonl(cache),
        'omitted_source_claims.jsonl':jsonl(omitted),'split_guard.json':encoded(guard)}
    for filename,content in artifacts.items():save_once(output/filename,content)
    source_paths=[source/'data_summary.json',*[source/(split+'.jsonl') for split in SPLITS],rollout_path,RELEASE,Path(__file__)]
    source_paths+=list(map(Path,base['inputs_sha256']))
    summary=dict(schema='sama-8b-v8-supplied-category-alignment',state='prepared_research_only',training_started=False,
        input_sha256={str(p):digest(p) for p in source_paths},prepared_sha256={f:digest(output/f) for f in artifacts},
        train_sources=len(prepared['train']),validation_sources=len(prepared['validation']),
        category_count=len({r['class_id'] for r in prepared['train']}),train_class_counts=dict(Counter(r['class_id'] for r in prepared['train'])),
        normal_training_sources=sum(not r['has_violation'] for r in prepared['train']),
        normal_validation_sources=sum(not r['has_violation'] for r in prepared['validation']),
        context_flagged_training_sources=sum(r['context_evidence_required'] for r in prepared['train']),
        generated_training_history_sources=len(history),generated_validation_history_sources=0,
        natural_questions=list(QUESTIONS),natural_targets_per_training_source=3,classification_targets_per_source=1,
        category_slots_per_update=1,natural_slots_per_update=3,normal_oversampling=False,
        first_selection_step=len(prepared['train']),planned_max_optimizer_steps=2*len(prepared['train']),
        first_selection_coverage=first,final_coverage=coverage(prepared['train'],plan,2*len(prepared['train'])),
        planned_examples=len(plan),new_feature_files_required=sum(r['new_cache_required'] for r in cache),
        reusable_feature_candidates=sum(not r['new_cache_required'] for r in cache),cache_validated=False,
        source_video_hashes_verified=verify_videos,original_labels_changed=False,original_annotations_changed=False,
        reference_answers_in_evaluation=False,scene_actor_plate_targets_used=False,penalty_targets_used=False,
        temporal_training=False,test_used_for_training_or_selection=False,development_used=False,
        quality_approved=False,production_approved=False,
        limitations=['Category-name supervision is derived from supplied labels, not newly verified visible explanations.',
            'Only five distinct normal training videos; repetition cannot add new scenes.',
            'Phone/tire categories retain source labels with explicit unknown visual support.',
            'Question paraphrases increase supervision tasks, not the number of independent videos.',
            'Generated training histories can contain model mistakes; they are context, never target truth.',
            'Fifteen reused validation videos cannot establish independent deployment accuracy.'],
        next_step='Validate question-conditioned caches and pass a bounded memory pilot before any full training. Evaluate natural answers, event recall and normal false alarms; preserve the current model.')
    save_once(output/'data_summary.json',encoded(summary));preflight(output)
    render_audit(output,summary,prepared,context)
    return summary


def preflight(output=OUT,verify_videos=False):
    summary=read(output/'data_summary.json')
    if summary['schema']!='sama-8b-v8-supplied-category-alignment':raise ValueError('Unexpected V8 schema.')
    for paths in ('input_sha256','prepared_sha256'):
        for path,expected in summary[paths].items():
            file=Path(path) if paths=='input_sha256' else output/path
            if digest(file)!=expected:raise ValueError('V8 input or prepared file changed: '+str(file))
    data={split:rows(output/(split+'.jsonl')) for split in ('train','validation')};guard=read(output/'split_guard.json')
    for split,records in data.items():
        expected={(r['video_id'],r['source_video_sha256']) for r in guard[split]}
        if {(r['video_id'],r['source_video_sha256']) for r in records}!=expected:raise ValueError('Prepared split membership differs.')
        for row in records:
            if split!='train' and row['training_history'] is not None:raise ValueError('Evaluation history leak.')
            if verify_videos and digest(row['video'])!=row['source_video_sha256']:raise ValueError('Changed video.')
    planned=rows(output/'schedule.jsonl')
    if planned!=schedule(data['train']):raise ValueError('V8 schedule changed.')
    cov=coverage(data['train'],planned,summary['first_selection_step'])
    if not cov['complete'] or cov!=summary['first_selection_coverage']:raise ValueError('Incomplete V8 source/task coverage.')
    return summary,data,planned


def render_audit(output,summary,data,flags):
    stream=io.StringIO();writer=csv.writer(stream);writer.writerow(['split','video_id','category','normal','context_evidence_required','generated_training_history'])
    for split,values in data.items():
        for row in values:writer.writerow([split,row['video_id'],row['class_id'],not row['has_violation'],row['context_evidence_required'],bool(row['training_history'])])
    (output/'audit.csv').write_text(stream.getvalue())
    esc=lambda x:html.escape(str(x));example=data['train'][0]
    (output/'audit.html').write_text('<!doctype html><meta charset="utf-8"><title>V8 data audit</title><style>body{font:16px system-ui;max-width:1100px;margin:40px auto;padding:20px;line-height:1.6}pre{white-space:pre-wrap;background:#f2f5f8;padding:20px}aside{background:#fff1cc;padding:18px}</style><h1>SAMA-8B V8 data preparation</h1><aside>Research category alignment only. No training has started, no fresh visual evidence has been confirmed, and the current model is unchanged. Original labels and source workbooks are preserved.</aside><h2>Coverage</h2><pre>'+esc(json.dumps({k:summary[k] for k in ['train_sources','validation_sources','normal_training_sources','category_count','context_flagged_training_sources','generated_training_history_sources','first_selection_step','planned_max_optimizer_steps','first_selection_coverage','new_feature_files_required','reusable_feature_candidates']},indent=2))+'</pre><h2>Derived targets: one training example</h2><pre>'+esc(json.dumps(example['messages'],ensure_ascii=False,indent=2))+'</pre><h2>Limits</h2><ul>'+''.join('<li>'+esc(t)+'</li>' for t in summary['limitations'])+'</ul><h2>Next</h2><p>'+esc(summary['next_step'])+'</p>')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true');args=parser.parse_args()
    summary=preflight(verify_videos=True)[0] if args.check else prepare()
    print(json.dumps({k:summary[k] for k in ['state','train_sources','validation_sources','category_count','normal_training_sources',
        'context_flagged_training_sources','generated_training_history_sources','first_selection_step','planned_max_optimizer_steps',
        'new_feature_files_required','reusable_feature_candidates','training_started']},indent=2))
