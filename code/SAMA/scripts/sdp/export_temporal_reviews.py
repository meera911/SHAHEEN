#!/usr/bin/env python3
"""Export complete reviewer-marked intervals/key frames for a future temporal training stage."""
import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

SDP = Path(__file__).resolve().parents[3]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--user-id',type=int,default=1)
    parser.add_argument('--database',type=Path,default=SDP/'SAMA/cctvgpt/var/cctvgpt.sqlite3')
    parser.add_argument('--output',type=Path,default=SDP/'SDP-sama/multiturn_8b/temporal_reviews.jsonl')
    args=parser.parse_args()
    connection=sqlite3.connect('file:'+str(args.database)+'?mode=ro',uri=True)
    connection.row_factory=sqlite3.Row
    records={};digests={}
    for row in connection.execute('''SELECT d.*,a.source_path,a.record,a.user_id FROM detections d JOIN analyses a
            ON a.id=d.analysis_id WHERE a.user_id=? AND d.source='reviewer' AND d.start_frame IS NOT NULL
            AND d.end_frame IS NOT NULL AND d.key_frame IS NOT NULL''',(args.user_id,)):
        record=json.loads(row['record'])
        key=(row['source_path'],row['class_id'],row['start_frame'],row['end_frame'],row['key_frame'],row['object_id'])
        if key in records:
            records[key]['analysis_ids'].append(row['analysis_id']);continue
        assert 0<=row['start_frame']<=row['key_frame']<=row['end_frame']<record['frame_count']
        if row['source_path'] not in digests:
            digest=hashlib.sha256()
            with Path(row['source_path']).open('rb') as source:
                for block in iter(lambda:source.read(1024*1024),b''):digest.update(block)
            digests[row['source_path']]=digest.hexdigest()
        records[key]=dict(video_id=record.get('video_id'),video=row['source_path'],
            source_video_sha256=digests[row['source_path']],class_id=row['class_id'],start_frame=row['start_frame'],
            end_frame=row['end_frame'],key_frame=row['key_frame'],track_id=row['object_id'],
            frame_index_base=0,end_frame_inclusive=True,annotation_source='reviewer',
            explanation=row['explanation'],analysis_ids=[row['analysis_id']])
    connection.close()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in records.values()))
    print(json.dumps(dict(complete_reviewed_events=len(records),output=str(args.output))))


if __name__=='__main__':main()
