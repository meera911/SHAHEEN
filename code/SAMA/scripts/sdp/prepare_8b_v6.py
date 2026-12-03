#!/usr/bin/env python3
"""Prepare a bounded pilot from supplied categories and presentation-time labels."""
import copy
import hashlib
import json
import math
from pathlib import Path

from resume_work import SDP
from prepare_timestamp_groundtruth import resolved_timelines, video_id
from test_sama_videos import save_json
from v5_schedule import schedule, coverage

SOURCE = SDP/'SDP-sama/temporal_groundtruth_v1'
OUT = SDP/'SDP-sama/multiturn_8b_v6'
STORAGE = Path('/media/basit/Backup Plus/SDP-training/SAMA_8B_SHAHEEN_V6')
OLD_FEATURES = Path('/media/basit/Backup Plus/SDP-training/SAMA_8B_SHAHEEN/features')
TIME_QUESTION = ('When does the traffic violation occur? Return only JSON with '
                 '"start_seconds" and "end_seconds". Use null values if no violation occurs.')
STEPS = 64


def read(path): return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def rows(path): return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def sample_indices(count, samples=32):
    return sorted(set(round(i*(count-1)/(samples-1)) for i in range(samples)))


def timing_input(row):
    # These are properties of the full input clip, never annotated boundaries.
    return ('\nClip duration: '+str(row['clip_duration_seconds'])+' seconds. '
            'Uniform sampled-frame times (seconds): '+json.dumps(row['sampled_frame_seconds'],separators=(',',':'))+
            '. Dense-frame times (seconds): '+json.dumps(row['dense_frame_seconds'],separators=(',',':'))+'.')


def select_training(records, count=32):
    groups = {}
    for r in records: groups.setdefault(r['class_id'],[]).append(r)
    for rs in groups.values():
        rs.sort(key=lambda r: hashlib.sha256(('v6-pilot-20261201:'+r['video_id']).encode()).hexdigest())
    selected = [r for key in sorted(groups) if int(key[-2:])>=18 for r in groups[key]]
    for key in sorted(groups):
        if int(key[-2:])<18: selected.append(groups[key][0])
    priority = ['SDP-'+str(n).zfill(2) for n in (1,4,5,7,6,11,14,3)]
    while len(selected)<count:
        previous = len(selected)
        for key in priority + sorted(set(groups)-set(priority)):
            unused=[r for r in groups.get(key,[]) if r not in selected]
            if unused and len(selected)<count: selected.append(unused[0])
        if len(selected)==previous: raise ValueError('Not enough distinct training videos.')
    return selected


def enrich(source, timeline):
    row=copy.deepcopy(source)
    row['id']='sama_'+row['video_id'].replace('.','_')
    indices=sample_indices(row['frame_count'])
    dense=sample_indices(len(indices),5)
    row['sampled_frame_indices']=indices
    row['sampled_frame_seconds']=[round(float(timeline['times'][i]),3) for i in indices]
    row['dense_frame_seconds']=[row['sampled_frame_seconds'][i] for i in dense]
    row['clip_duration_seconds']=round(float(max(t+d for t,d in zip(timeline['times'],timeline['durations']))),6)
    target={k:None for k in ('start_seconds','end_seconds')}
    if row['has_violation']:
        # Floor milliseconds so rounding never moves an endpoint past the clip.
        target=dict(zip(target,[math.floor(v*1000+1e-7)/1000 for v in row['bounded_interval_seconds']]))
    row['messages'].extend([dict(role='user',content=TIME_QUESTION+timing_input(row)),
                            dict(role='assistant',content=json.dumps(target,separators=(',',':')))])
    return row


def preflight(root=OUT, verify_videos=False):
    summary=read(root/'data_summary.json')
    if summary['schema']!='sama-8b-v6-supplied-temporal-pilot': raise ValueError('Unexpected V6 schema.')
    for path,expected in summary['input_sha256'].items():
        if digest(path)!=expected: raise ValueError('V6 input changed: '+path)
    data={s:rows(root/(s+'.jsonl')) for s in ('train','validation')}
    forbidden=set()
    for split in ('test','development'):
        forbidden.update(r['source_video_sha256'] for r in rows(SOURCE/(split+'.jsonl')))
    seen=set()
    for split,records in data.items():
        if digest(root/(split+'.jsonl'))!=summary['prepared_sha256'][split]: raise ValueError('Prepared V6 split changed.')
        allowed={r['source_video_sha256'] for r in rows(SDP/'SDP-sama/multiturn_8b_v2'/(split+'.jsonl'))}
        for row in records:
            sha=row['source_video_sha256']
            if (row['split']!=split or row['annotation_source']!='user_supplied_groundtruth' or
                len(row['messages'])!=10 or not row['sampling_eligible'] or sha not in allowed or sha in seen or sha in forbidden):
                raise ValueError('Invalid V6 source or split overlap: '+row['video_id'])
            if row['class_id']!='SDP-'+row['video_id'].split('.')[0].zfill(2): raise ValueError('Category mapping changed.')
            seen.add(sha)
            if verify_videos and digest(row['video'])!=sha: raise ValueError('Source video bytes changed.')
            for turn in range(4):
                if not (OLD_FEATURES/(row['id']+f'.turn{turn}.pt')).is_file(): raise ValueError('Missing original feature cache.')
    planned=schedule(data['train'],data['train'],STEPS,turns=range(5),classification_slots=1,question_count=5)
    cov=coverage(planned,STEPS,data['train'],data['train'],range(5))
    if not cov['complete']: raise ValueError('Selection would precede complete task exposure.')
    return summary,data,planned,cov


def main():
    original=read(SOURCE/'data_summary.json')
    for path,expected in original['inputs_sha256'].items():
        if digest(path)!=expected: raise ValueError('Original supplied input changed: '+path)
    dataset={video_id(r['video_id']):r for r in read(SDP/'SDP-sama/dataset.json')['videos']}
    timelines,_=resolved_timelines(SOURCE,dataset)
    records={'train':select_training(rows(SOURCE/'train.jsonl')),'validation':rows(SOURCE/'validation.jsonl')}
    enriched={s:[enrich(r,timelines[r['video_id']]) for r in rs] for s,rs in records.items()}
    OUT.mkdir(exist_ok=True)
    fingerprints={}
    for split,rs in enriched.items():
        text=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs)
        path=OUT/(split+'.jsonl')
        if path.exists() and path.read_text()!=text: raise ValueError('Existing V6 split differs; create a new version.')
        path.write_text(text); fingerprints[split]=digest(path)
    inputs={str(SOURCE/'data_summary.json'):digest(SOURCE/'data_summary.json'),**original['inputs_sha256']}
    for name in ('train.jsonl','validation.jsonl','test.jsonl','development.jsonl','video_timeline_audit.json','decoded_timeline_checks.json'):
        inputs[str(SOURCE/name)]=digest(SOURCE/name)
    summary=dict(schema='sama-8b-v6-supplied-temporal-pilot',input_sha256=inputs,prepared_sha256=fingerprints,
        training_sources=len(enriched['train']),training_reserve=122-len(enriched['train']),validation_sources=len(enriched['validation']),
        categories=sorted({r['class_id'] for r in enriched['train']}),normal_training_sources=sum(not r['has_violation'] for r in enriched['train']),
        optimizer_steps=STEPS,natural_questions=5,first_evaluation_step=STEPS,
        category_mapping='supplied video prefix to numbered catalog row',timestamp_source=str(SOURCE),
        test_used_for_training_or_selection=False,development_used=False,original_files_modified=False,
        full_clip_uniform_sampling=True,groundtruth_boundaries_in_inputs=False,
        natural_qa='Original supplied annotations; not independently audited for visibility or plate readability.',
        reference_history_training='Deterministic mix of clean supplied histories and independent questions.',
        generated_history_training=False,reference_history_in_generation=False,
        legal_facts='Catalog retrieval only; penalty QA excluded from SFT.',production_approved=False)
    p=OUT/'data_summary.json'
    if p.exists() and read(p)!=summary: raise ValueError('V6 design differs; create a new version.')
    save_json(p,summary)
    _,_,_,cov=preflight(verify_videos=True)
    save_json(OUT/'preflight.json',dict(passed=True,source_video_hashes_reverified=True,coverage=cov,gpu_used=False))
    print(json.dumps(dict(ready=True,train=summary['training_sources'],validation=summary['validation_sources'],coverage=cov),indent=2))


if __name__=='__main__':main()
