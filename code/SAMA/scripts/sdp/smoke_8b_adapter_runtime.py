#!/usr/bin/env python3
"""Test the candidate through SHAHEEN's real worker without adding production records."""
import json
import os
import sqlite3
import subprocess
from pathlib import Path

from finetune_8b_v3 import OUT,STORAGE
from resume_work import GPU_UUID,SDP
from test_sama_videos import save_json


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID:raise ValueError('GPU 1 only')
    database=Path('/tmp/cctvgpt-interface-qa/cctvgpt.sqlite3')
    connection=sqlite3.connect('file:'+str(database)+'?mode=ro',uri=True)
    row=connection.execute("SELECT source_path,record FROM analyses WHERE id='AN-1523EEC9E81B'").fetchone();connection.close()
    if not row:raise ValueError('The real 16-frame QA clip is unavailable.')
    record=json.loads(row[1]);directory=STORAGE/'runtime_smoke';directory.mkdir(exist_ok=True)
    for key in ['mask_root','overlay_path','preview_path']:record.pop(key,None)
    release=json.loads((SDP/'SDP-sama/current_8b_adapter_release.json').read_text())
    record.update(model_key='sama-8b-shaheen',tracks=[],target='the white SUV',experimental_test=True,adapter_sha256=release['adapter_sha256'])
    if record['frame_count']!=16:raise ValueError('Use only the bounded 16-frame real QA clip.')
    job=dict(kind='analysis',source=row[0],record=record,directory=str(directory),runtime_validation=True,
        question='Describe the visible road scene and the white SUV.',target='the white SUV',detections=[],
        progress=str(directory/'progress.json'),result=str(directory/'result.json'))
    config=directory/'input.json';save_json(config,job)
    subprocess.run([str(SDP/'.envs/sama/bin/python'),'-u',str(SDP/'SAMA/cctvgpt/model_worker.py'),str(config)],check=True)
    result=json.loads(Path(job['result']).read_text());record=result['record']
    masks=list((Path(record['mask_root'])/'track_0').glob('frame_*.png'))
    from PIL import Image
    nonempty=0
    for path in masks:
        with Image.open(path) as mask:nonempty+=mask.getbbox() is not None
    assert result['answer'].strip() and not result.get('error') and len(masks)==16
    assert nonempty>0,'All native masks were empty.'
    assert record['model_suggestion']['class_id'] in {f'SDP-{i:02d}' for i in range(1,21)}
    assert record['model_suggestion']['event_interval_available'] is False
    assert Path(record['preview_path']).is_file() and Path(record['overlay_path']).is_file()
    summary=dict(passed=True,scope='Runtime integration, not semantic accuracy approval',production_database_modified=False,
        real_source_frames=16,native_masks=len(masks),nonempty_masks=nonempty,answer=result['answer'],adapter_loaded=True,
        model_suggestion=record['model_suggestion'],
        segmentation_language_adapter_disabled=True,result=job['result'])
    save_json(OUT/'runtime_smoke.json',summary)
    for path in [OUT/'adapter_release.json',SDP/'SDP-sama/current_8b_adapter_release.json']:
        release=json.loads(path.read_text());release['runtime_smoke_passed']=True
        release['passed']=bool(release.get('technical_checks_passed') is True and release.get('quality_review_passed') is True)
        save_json(path,release)
    import time
    save_json(OUT/'worker_progress.json',dict(stage='8B training, fresh testing and native-mask runtime checks complete',updated_at=time.time()))
    import project_report
    import plot_8b_evaluation
    plot_8b_evaluation.main()
    project_report.main()


if __name__=='__main__':main()
