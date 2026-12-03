#!/usr/bin/env python3
"""Validate V6 in the real SHAHEEN worker before exposing research-only tests."""
import argparse
import json
import os
from pathlib import Path
import sqlite3
import subprocess

from prepare_8b_v6 import OUT,STORAGE,preflight,digest,read
from resume_work import SDP,GPU_UUID
from test_sama_videos import save_json


def prepare():
    preflight();training=read(OUT/'train_result.json');evaluation=read(OUT/'evaluation.json')
    if not training['passed'] or not evaluation['technical_checks_passed']:raise ValueError('V6 training and evaluation are required.')
    revision=read(SDP/'.checkpoints/SAMA_8B/weights_manifest.json')['revision'];weights=STORAGE/'adapter/adapter_model.safetensors'
    value=dict(model_key='sama-8b-shaheen-v6',adapter=str(weights.parent),adapter_sha256=digest(weights),revision=revision,
        technical_checks_passed=True,passed=False,quality_review_passed=False,runtime_smoke_passed=False,
        evaluation_scope='development_validation',
        metrics=dict(base=dict(correct=evaluation['baseline']['category_correct'],videos=15),
            adapted=dict(correct=evaluation['candidate']['category_correct'],videos=15,
                normal_false_positives=evaluation['candidate']['normal_category_false_positives'],normal_videos=2,
                event_mean_temporal_iou=evaluation['candidate']['event_mean_temporal_iou'])),
        runtime_event_timing_enabled=False,
        reason='Research only: 6/15 reused validation categories matched; open-ended chat and event timing remain unreliable.',
        evaluation_file=str(OUT/'evaluation.json'))
    path=OUT/'adapter_release.json'
    if path.exists():
        previous=read(path)
        if previous['adapter_sha256']!=value['adapter_sha256']:raise ValueError('V6 adapter bytes changed.')
        value['runtime_smoke_passed']=previous.get('runtime_smoke_passed',False)
    save_json(path,value);print(json.dumps(dict(prepared=True,production_approved=False,adapter_sha256=value['adapter_sha256'])))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    if args.prepare_only:prepare();return
    preflight();release=read(OUT/'adapter_release.json');sha=digest(STORAGE/'adapter/adapter_model.safetensors')
    if sha!=release['adapter_sha256']:raise ValueError('V6 weights do not match the release manifest.')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID:raise ValueError('GPU 1 only.')
    if os.environ.get('SAMA_8B_GUARDED_CONTROLLER_PID')!=str(os.getppid()):raise ValueError('Use the guarded --v6-runtime controller.')
    database=SDP/'SAMA/cctvgpt/var/cctvgpt.sqlite3'
    with sqlite3.connect('file:'+str(database)+'?mode=ro',uri=True) as connection:
        row=connection.execute("SELECT source_path,record FROM analyses WHERE id='AN8R-01BC7F8031C8'").fetchone()
    if not row or not Path(row[0]).is_file():raise ValueError('The existing 16-frame runtime fixture is unavailable.')
    record=json.loads(row[1])
    if record['frame_count']!=16:raise ValueError('Only the bounded 16-frame runtime fixture is allowed.')
    for key in ['mask_root','overlay_path','preview_path','model_suggestion','dataset_class_id','supplied_reference']:
        record.pop(key,None)
    record.update(model_key='sama-8b-shaheen-v6',tracks=[],target='the white SUV',experimental_test=True,adapter_sha256=sha)
    folder=STORAGE/'runtime_smoke';folder.mkdir(exist_ok=True)
    worker=str(SDP/'SAMA/cctvgpt/model_worker.py');python=str(SDP/'.envs/sama/bin/python')
    question='Describe the visible road scene and the white SUV.'
    job=dict(kind='analysis',source=row[0],record=record,directory=str(folder),runtime_validation=True,
        question=question,target='the white SUV',detections=[],progress=str(folder/'progress.json'),result=str(folder/'result.json'))
    config=folder/'input.json';save_json(config,job)
    subprocess.run([python,'-u',worker,str(config)],check=True)
    result=read(folder/'result.json');saved=result['record']
    masks=list((Path(saved['mask_root'])/'track_0').glob('frame_*.png'))
    from PIL import Image
    nonempty=0
    for path in masks:
        with Image.open(path) as image:nonempty+=image.getbbox() is not None
    if len(masks)!=16 or not nonempty or result['generation']['engine']!='SAMA':raise ValueError('V6 native-mask or generation check failed.')
    if saved['model_suggestion']['adapter_sha256']!=sha:raise ValueError('Wrong classifier adapter.')
    if not Path(saved['overlay_path']).is_file() or not Path(saved['preview_path']).is_file():raise ValueError('Playable evidence is missing.')
    follow=dict(job,kind='chat',record=saved,target='',question='What does the white SUV do?',
        history=[dict(role='user',content=question),dict(role='assistant',content=result['generation']['model_output'])],
        result=str(folder/'followup.json'))
    follow_config=folder/'followup-input.json';save_json(follow_config,follow)
    subprocess.run([python,'-u',worker,str(follow_config)],check=True)
    reply=read(folder/'followup.json');generation=reply['generation']
    if generation['history_messages_used']!=2 or generation['cached_response'] is not False or generation['adapter_sha256']!=sha:
        raise ValueError('V6 follow-up did not retain real model history and identity.')
    smoke=dict(passed=True,adapter_sha256=sha,scope='Runtime integration only, not accuracy approval',
        real_source_frames=16,native_masks=len(masks),nonempty_masks=nonempty,answer=result['answer'],followup=reply['answer'],
        history_messages_used=2,segmentation_language_adapter_disabled=True,production_database_modified=False,
        result=str(folder/'result.json'))
    save_json(OUT/'runtime_smoke.json',smoke);release.update(runtime_smoke_passed=True,passed=False,quality_review_passed=False)
    save_json(OUT/'adapter_release.json',release);print(json.dumps(smoke,indent=2))


if __name__=='__main__':main()
