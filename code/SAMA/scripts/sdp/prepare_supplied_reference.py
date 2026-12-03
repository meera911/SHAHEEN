#!/usr/bin/env python3
"""Prepare lightweight UI references without modifying source data or model splits."""
from bisect import bisect_left,bisect_right
import json
from pathlib import Path
import sys

from prepare_8b_v6 import SOURCE,read,rows,digest
from prepare_timestamp_groundtruth import resolved_timelines,video_id,SDP
sys.path.insert(0,str(SDP/'SAMA/cctvgpt'))
from supplied_reference import INDEX,SCHEMA,checksum
from test_sama_videos import save_json


def reference_record(row,timeline):
    times=[round(float(t),9) for t in timeline['times']]
    duration=float(max(t+d for t,d in zip(timeline['times'],timeline['durations'])))
    value=dict(video_id=row['video_id'],class_id=row['class_id'],has_violation=row['has_violation'],
        catalog=row['catalog'],frame_count=len(times),frame_timestamps=times,source_duration_seconds=duration,
        category_source='Numbered video prefix mapped to supplied Violations.xlsx row',
        category_file='Violations.xlsx',timestamp_file='ViolationTimestamps.xlsx',timestamp_row=row['timestamp_row'],
        interval=None,start_frame=None,end_frame=None,preview_frame=None,evidence_frames=[])
    if not row['has_violation']:
        value['evidence_frames']=[dict(frame=0,timestamp=times[0],kind='reference_context',label='Supplied annotation: no violation interval')]
        return value
    start,end=row['bounded_interval_seconds']
    first,last,preview=(row[k] for k in ('start_frame_derived','end_frame_inclusive_derived','preview_frame_derived'))
    before=max(0,bisect_right(times,max(0,start-.5))-1)
    after=min(len(times)-1,bisect_left(times,min(times[-1],end+.5)))
    selected=([(before,'reference_before','Before supplied interval')] if times[before]<start else [])+[(first,'reference_start','Start of supplied interval'),
        (preview,'reference_within','Within supplied interval · derived preview'),
        (last,'reference_end','End of supplied interval')]+([(after,'reference_after','After supplied interval')] if times[after]>=end else [])
    value.update(interval=dict(start_seconds=row['start_seconds'],end_seconds=row['end_seconds'],
        playback_start_seconds=start,playback_end_seconds=end,end_was_bounded=row['end_was_bounded']),
        start_frame=first,end_frame=last,preview_frame=preview,
        preview_method='Derived midpoint preview; no single evidence frame was supplied',
        evidence_frames=[dict(frame=f,timestamp=times[f],kind=kind,label=label) for f,kind,label in selected])
    return value


def main():
    summary=read(SOURCE/'data_summary.json')
    for path,expected in summary['inputs_sha256'].items():
        if digest(path)!=expected:raise ValueError('Supplied source changed: '+path)
    data={video_id(r['video_id']):r for r in read(SDP/'SDP-sama/dataset.json')['videos']}
    timelines,_=resolved_timelines(SOURCE,data);records={}
    for row in rows(SOURCE/'all_annotations.jsonl'):
        if not row['video_available']:continue
        if row['annotation_source']!='user_supplied_groundtruth' or row['class_id']!='SDP-'+row['video_id'].split('.')[0].zfill(2):
            raise ValueError('Unexpected supplied-reference mapping.')
        key=row['source_video_sha256']
        if key in records:raise ValueError('Two annotations share source bytes.')
        records[key]=reference_record(row,timelines[row['video_id']])
    paths=[SOURCE/n for n in ('data_summary.json','all_annotations.jsonl','video_timeline_audit.json','decoded_timeline_checks.json')]
    inputs={**summary['inputs_sha256'],**{str(p):digest(p) for p in paths}}
    value=dict(schema=SCHEMA,input_sha256=inputs,records_sha256=checksum(records),records=records,
        matched_videos=len(records),source_files_modified=False,training_started=False,application_reviews_modified=False)
    save_json(INDEX,value)
    print(json.dumps(dict(index=str(INDEX),videos=len(records),positive=sum(r['has_violation'] for r in records.values()),
        normal=sum(not r['has_violation'] for r in records.values()),gpu_used=False)))


if __name__=='__main__':main()
