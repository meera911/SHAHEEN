#!/usr/bin/env python3
"""Save an immutable, clearly labeled real runtime result in the local review workspace."""
import hashlib
import argparse
import json
import os
import shutil
import sqlite3
import tempfile
from datetime import datetime,timezone
from pathlib import Path

from finetune_8b_v3 import OUT,STORAGE
from resume_work import SDP
from test_sama_videos import save_json


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--v4',action='store_true');args=parser.parse_args()
    out,storage=OUT,STORAGE
    if args.v4:
        from finetune_8b_v4 import OUT as out,STORAGE as storage
    filename='SAMA-8B'+(' v4' if args.v4 else '')+' research runtime example - 16 frames.mp4'
    smoke=json.loads((out/'runtime_smoke.json').read_text())
    if smoke.get('passed') is not True:raise ValueError('A successful actual runtime test is required.')
    release=json.loads((out/'adapter_release.json').read_text())
    result=json.loads(Path(smoke['result']).read_text())
    job=json.loads((storage/'runtime_smoke/input.json').read_text())
    record=result['record'];signature=release['adapter_sha256']
    if record['model_suggestion']['adapter_sha256']!=signature:raise ValueError('Runtime result belongs to another adapter.')
    data=SDP/'SAMA/cctvgpt/var';identifier='AN8R-'+signature[:12].upper()
    connection=sqlite3.connect(str(data/'cctvgpt.sqlite3'));connection.execute('PRAGMA foreign_keys=ON')
    if not connection.execute('SELECT 1 FROM analyses WHERE id=?',(identifier,)).fetchone():
        destination=data/'uploads'/identifier
        if destination.exists():raise ValueError('A partial example directory already exists; inspect it before retrying.')
        folder=Path(tempfile.mkdtemp(prefix='.research-example-',dir=data/'uploads'))
        try:
            shutil.copyfile(job['source'],folder/'source.mp4')
            shutil.copyfile(record['preview_path'],folder/'preview.mp4')
            shutil.copyfile(record['overlay_path'],folder/'overlay.mp4')
            shutil.copytree(record['mask_root'],folder/'masks')
            save_json(folder/'original_runtime_result.json',result)
            os.replace(folder,destination)
        except BaseException:
            if folder.exists():shutil.rmtree(folder)
            raise
        record=dict(record,mask_root=str(destination/'masks'),preview_path=str(destination/'preview.mp4'),
            overlay_path=str(destination/'overlay.mp4'),experimental_test=True,runtime_test_clip=True,
            source_description='Real 16-frame runtime-integration clip; not a full benchmark video.',
            source_sha256=hashlib.sha256((destination/'source.mp4').read_bytes()).hexdigest())
        timestamp=datetime.now(timezone.utc).isoformat()
        connection.execute('INSERT INTO analyses(id,user_id,filename,source_path,created_at,completed_at,status,summary,record,origin) VALUES(?,?,?,?,?,?,?,?,?,?)',
            (identifier,1,filename,str(destination/'source.mp4'),timestamp,
             timestamp,'completed',result['answer'],json.dumps(record), 'experiment'))
        connection.executemany('INSERT INTO messages(analysis_id,role,content,created_at) VALUES(?,?,?,?)',
            [(identifier,'user',job['question'],timestamp),(identifier,'assistant',result['answer'],timestamp)])
        connection.commit()
    connection.close()
    summary=dict(analysis_id=identifier,url='http://127.0.0.1:8787/#/analysis/'+identifier,
        source='Actual completed candidate runtime test',frames=16,quality_approved=False,reviewer_events_created=0,
        filename=filename,adapter_sha256=signature,model_key='sama-8b-shaheen-v4' if args.v4 else 'sama-8b-shaheen')
    save_json(SDP/'reports/shaheen'/('v4_research_example.json' if args.v4 else 'research_example.json'),summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
