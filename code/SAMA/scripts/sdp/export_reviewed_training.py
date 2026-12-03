#!/usr/bin/env python3
"""Export complete owned reviews and verify source bytes before training."""
import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

SDP=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(SDP/'SAMA/cctvgpt'))
from training_review import export_reviews,queue_items


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database',type=Path,default=SDP/'SAMA/cctvgpt/var/cctvgpt.sqlite3')
    parser.add_argument('--user-id',type=int,default=1)
    parser.add_argument('--output',type=Path,default=SDP/'SDP-sama/reviewed_training/annotations.jsonl')
    args=parser.parse_args()
    connection=sqlite3.connect('file:'+str(args.database.resolve())+'?mode=ro',uri=True);connection.row_factory=sqlite3.Row
    rows=export_reviews(connection,args.user_id);queue=queue_items(connection,args.user_id);connection.close()
    hashes={}
    for row in rows:
        path=Path(row['video'])
        if path not in hashes:
            digest=hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
            hashes[path]=digest.hexdigest()
        if hashes[path]!=row['source_video_sha256']:raise ValueError('Reviewed source changed: '+str(path))
        row['source_hash_verified_at_export']=True
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temporary=args.output.with_suffix('.partial')
    temporary.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows));temporary.replace(args.output)
    summary=dict(reviewed_samples=len(rows),reviewed_sources=len(hashes),events=sum(r['kind']=='event' for r in rows),
        normal_clips=sum(r['kind']=='normal_clip' for r in rows),pending_sources=sum(r['review_state']!='complete' for r in queue),
        splits={split:sum(r['split']==split for r in rows) for split in ['train','validation']},
        test_included=False,all_exported_sources_hash_verified=True,output=str(args.output))
    args.output.with_suffix('.summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
