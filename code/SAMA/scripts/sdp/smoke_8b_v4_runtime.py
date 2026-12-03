#!/usr/bin/env python3
"""Check the separately named v4 research candidate in the real SHAHEEN worker."""
import hashlib
import json
import os
import sqlite3
import subprocess
from pathlib import Path

from finetune_8b_v4 import OUT,STORAGE
from resume_work import SDP,GPU_UUID
from test_sama_videos import save_json
import finetune_sama_8b as engine


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID:raise ValueError('Physical GPU 1 only.')
    release_path=OUT/'adapter_release.json';release=json.loads(release_path.read_text())
    digest=hashlib.sha256((STORAGE/'adapter/adapter_model.safetensors').read_bytes()).hexdigest()
    if digest!=release['adapter_sha256']:raise ValueError('Candidate bytes changed.')
    marker=OUT/'runtime_smoke.json'
    if marker.exists() and json.loads(marker.read_text()).get('adapter_sha256')==digest:
        if json.loads(marker.read_text()).get('passed'):return
    database=SDP/'SAMA/cctvgpt/var/cctvgpt.sqlite3'
    with sqlite3.connect('file:'+str(database)+'?mode=ro',uri=True) as connection:
        row=connection.execute("SELECT source_path,record FROM analyses WHERE id='AN8R-01BC7F8031C8'").fetchone()
    if not row:raise ValueError('The persisted 16-frame runtime example is unavailable.')
    record=json.loads(row[1]);folder=STORAGE/'runtime_smoke';folder.mkdir(exist_ok=True)
    if record['frame_count']!=16:raise ValueError('Only the bounded 16-frame example is allowed.')
    for key in ['mask_root','overlay_path','preview_path','model_suggestion']:record.pop(key,None)
    record.update(model_key='sama-8b-shaheen-v4',tracks=[],target='the white SUV',experimental_test=True,adapter_sha256=digest)
    job=dict(kind='analysis',source=row[0],record=record,directory=str(folder),runtime_validation=True,
        question='Describe the visible road scene and the white SUV.',target='the white SUV',detections=[],
        progress=str(folder/'progress.json'),result=str(folder/'result.json'))
    config=folder/'input.json';save_json(config,job);engine.ROOT=OUT
    engine.progress('Checking v4 descriptions and native masks in the real SHAHEEN worker')
    subprocess.run([str(SDP/'.envs/sama/bin/python'),'-u',str(SDP/'SAMA/cctvgpt/model_worker.py'),str(config)],check=True)
    result=json.loads((folder/'result.json').read_text());saved=result['record']
    masks=list((Path(saved['mask_root'])/'track_0').glob('frame_*.png'))
    from PIL import Image
    nonempty=0
    for path in masks:
        with Image.open(path) as mask:nonempty+=mask.getbbox() is not None
    if not result['answer'].strip() or len(masks)!=16 or nonempty==0:raise ValueError('The real runtime test failed.')
    if saved['model_suggestion']['adapter_sha256']!=digest:raise ValueError('Category suggestion uses the wrong adapter.')
    if not Path(saved['overlay_path']).is_file() or not Path(saved['preview_path']).is_file():raise ValueError('Missing playable evidence.')
    summary=dict(passed=True,adapter_sha256=digest,scope='Runtime integration, not accuracy approval',
        real_source_frames=16,native_masks=len(masks),nonempty_masks=nonempty,answer=result['answer'],
        model_suggestion=saved['model_suggestion'],production_database_modified=False,
        segmentation_language_adapter_disabled=True,result=str(folder/'result.json'))
    save_json(marker,summary);release.update(runtime_smoke_passed=True,passed=False,quality_review_passed=False)
    save_json(release_path,release)
    engine.progress('V4 development comparison and real-worker runtime check complete',normal_use_approved=False)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
