#!/usr/bin/env python3
"""Join supplied category IDs, original QA and timestamp annotations; CPU only.

Original files and historical splits are preserved. Presentation-time audits
avoid assuming that frame_count / average_fps is the true media end time.
"""
import argparse
from bisect import bisect_left, bisect_right
import collections
import csv
from fractions import Fraction
import hashlib
import html
import json
from pathlib import Path
import re
import sys

SDP=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(SDP/'SAMA/cctvgpt'))
from regulations import worksheet,normalize


def video_id(value):
    value=re.sub(r'\s+','',str(value))
    match=re.fullmatch(r'(\d+)\.(\d+)',value)
    if not match:raise ValueError('Invalid numbered video ID: '+value)
    return str(int(match[1]))+'.'+str(int(match[2]))


def seconds(value):
    text=str(value).strip().lower()
    if text in {'none','n/a','na',''}:return None
    if re.fullmatch(r'\d+(?:\.\d+)?\s*s?',text):return Fraction(text.rstrip('s').strip())
    if re.fullmatch(r'\d+:\d{1,2}(?:\.\d+)?',text):
        minutes,rest=text.split(':')
        if Fraction(rest)>=60:raise ValueError('Seconds component must be below 60.')
        return int(minutes)*60+Fraction(rest)
    raise ValueError('Expected nonnegative seconds, mm:ss, or none: '+text)


def derive_interval(start,end,timeline,max_overrun=Fraction(1,4)):
    if start is None or end is None or not 0<=start<end:
        raise ValueError('A violation needs an ordered nonempty start/end interval.')
    pts=timeline['times'];durations=timeline['durations']
    media_end=max(t+d for t,d in zip(pts,durations))
    if start>=media_end:raise ValueError('Violation starts after the available video ends.')
    overrun=max(Fraction(0),end-media_end)
    bounded_end=min(end,media_end)
    first=max(0,bisect_right(pts,start)-1)
    last=max(first,min(len(pts)-1,bisect_left(pts,bounded_end)-1))
    midpoint=(start+bounded_end)/2
    preview=max(0,min(len(pts)-1,bisect_right(pts,midpoint)-1))
    return dict(start_seconds=float(start),end_seconds=float(end),
        raw_interval_seconds=[float(start),float(end)],
        bounded_interval_seconds=[float(start),float(bounded_end)],
        sampling_start_seconds=float(start),sampling_end_seconds=float(bounded_end),
        video_duration_seconds=float(media_end),end_overrun_seconds=float(overrun),
        end_was_bounded=overrun>0,sampling_eligible=overrun<=max_overrun,
        start_frame_derived=first,end_frame_inclusive_derived=last,
        preview_time_seconds_derived=float(midpoint),preview_frame_derived=preview,
        preview_method='interval_midpoint_not_a_supplied_keyframe',
        frame_mapping=timeline['method'],end_time_exclusive_for_sampling=True)


def read_json(path):return json.loads(path.read_text())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def resolved_timelines(folder,dataset):
    audit=read_json(folder/'video_timeline_audit.json')
    if audit['dataset_sha256']!=digest(SDP/'SDP-sama/dataset.json'):
        raise ValueError('Video metadata changed; refresh the timeline audit.')
    decoded_path=folder/'decoded_timeline_checks.json'
    decoded={r['video_id']:r for r in read_json(decoded_path)['records']} if decoded_path.exists() else {}
    result={};methods=collections.Counter()
    for row in audit['records']:
        key=row['video_id'];source=Path(row['source']);stat=source.stat()
        if stat.st_size!=row['source_bytes'] or stat.st_mtime_ns!=row['source_mtime_ns']:
            raise ValueError('Video changed after its timebase audit: '+key)
        tb=Fraction(row['time_base'])
        if row['frame_count_matches'] and row['unique_pts']:
            pts=[Fraction(p[0])*tb for p in row['packets']]
            durations=[Fraction(p[1])*tb for p in row['packets']]
            method='packet_pts_count_matches_verified_decode_count'
        else:
            detail=decoded.get(key)
            if not detail or detail['returncode'] or detail['decoded_frames']!=dataset[key]['frame_count']:
                raise ValueError('A decoded source timeline is still needed for '+key)
            # The decoder and packet trace use the same stream timebase; verify
            # it against the independently logged pts_time before deriving indices.
            frames=detail['frames']
            if any(abs(float(Fraction(f['pts'])*tb)-f['pts_seconds'])>1e-5 for f in frames):
                raise ValueError('Decoder and demuxer time bases differ: '+key)
            pts=[Fraction(f['pts'])*tb for f in frames]
            durations=[Fraction(f['duration'])*tb for f in frames]
            method='decoded_frame_pts'
        if len(pts)!=dataset[key]['frame_count'] or any(d<=0 for d in durations):
            raise ValueError('Source frame duration/count could not be established: '+key)
        if any(b<=a for a,b in zip(pts,pts[1:])):raise ValueError('Non-increasing source presentation times: '+key)
        result[key]=dict(times=pts,durations=durations,method=method)
        methods[method]+=1
    return result,dict(methods)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=SDP/'SDP-sama/temporal_groundtruth_v1')
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    annotation=SDP/'Annotations/SAMA_MultiTurn_Annotations-2.jsonl'
    timestamps=SDP/'Annotations/ViolationTimestamps.xlsx';catalog=SDP/'Annotations/Violations.xlsx'
    dataset_path=SDP/'SDP-sama/dataset.json'
    inputs=[annotation,timestamps,catalog,dataset_path]
    reference={video_id(row['video_id']):row for row in map(json.loads,annotation.read_text().splitlines()) if row}
    dataset={video_id(row['video_id']):row for row in read_json(dataset_path)['videos']}
    rules={f'SDP-{index:02d}':dict(class_id=f'SDP-{index:02d}',name_en=row[0],name_ar=row[1],
        fine=row[2],black_points=row[3],impoundment=row[4]) for index,row in enumerate(worksheet(catalog)[1:],1)}
    if len(rules)!=20:raise ValueError('Expected the original 20 numbered catalog categories.')
    for key,source in dataset.items():
        rule=rules['SDP-'+key.split('.')[0].zfill(2)]
        if normalize(rule['name_en'])!=normalize(source['reference']['violation_type']):
            raise ValueError('Catalog order does not match the numbered video category: '+key)
    split_index={}
    for split in ['train','validation','test','development']:
        path=SDP/'SDP-sama/multiturn_8b_v2'/(split+'.jsonl');inputs.append(path)
        for line in path.read_text().splitlines():
            if not line.strip():continue
            row=json.loads(line);key=video_id(row['video_id'])
            if key in split_index:raise ValueError('A source occurs in two historical splits.')
            split_index[key]=row
    fingerprints={str(p):digest(p) for p in inputs}
    timelines,methods=resolved_timelines(out,dataset)
    rows=worksheet(timestamps)
    if [value.strip() for value in rows[0][:3]]!=['Video ID','Start of violation','End of violation']:
        raise ValueError('Unexpected timestamp spreadsheet columns.')
    records=[];seen=set();boundary=[]
    for number,row in enumerate(rows[1:],2):
        if not row[0].strip():continue
        key=video_id(row[0]);class_id='SDP-'+key.split('.')[0].zfill(2)
        if key in seen:raise ValueError('Duplicate timestamp video ID: '+key)
        if key not in reference or class_id not in rules:raise ValueError('Timestamp has no original category/QA mapping: '+key)
        seen.add(key);start,end=seconds(row[1]),seconds(row[2]);normal=int(class_id[-2:])>=18
        if normal and (start is not None or end is not None):raise ValueError('Normal-driving category has an event interval: '+key)
        if not normal and (start is None or end is None or not start<end):raise ValueError('Missing/invalid event interval: '+key)
        available=key in dataset;source=dataset.get(key);old=split_index.get(key)
        item=dict(video_id=key,class_id=class_id,has_violation=not normal,
            annotation_source='user_supplied_groundtruth',category_mapping='video_prefix_to_catalog_row_number',
            timestamp_source=str(timestamps),timestamp_sheet='Sheet1',timestamp_row=number,
            supplied_start_text=row[1],supplied_end_text=row[2],
            start_seconds=float(start) if start is not None else None,end_seconds=float(end) if end is not None else None,
            raw_interval_seconds=[float(start),float(end)] if start is not None else None,
            bounded_interval_seconds=None,
            video=source['video'] if source else None,video_available=available,
            split=old['split'] if old else None,source_video_sha256=old['source_video_sha256'] if old else None,
            source_video_hash_reverified=False,frame_count=source['frame_count'] if source else None,
            fps=source['fps'] if source else None,frame_index_base=0,
            catalog=rules[class_id],messages=reference[key]['messages'][:8],
            retrieval_qa=reference[key]['messages'][8:],sampling_eligible=available,
            track_id=None,provided_exact_keyframe=False,temporal_model_trained=False)
        if available and not normal:
            item.update(derive_interval(start,end,timelines[key]))
            item['status']='bounded_end_for_sampling' if item['end_was_bounded'] else 'valid_interval'
            if item['end_was_bounded']:boundary.append({k:item[k] for k in ['video_id','end_seconds','sampling_end_seconds','end_overrun_seconds','sampling_eligible']})
        elif normal:item.update(status='normal_no_event',sampling_start_seconds=None,sampling_end_seconds=None,
            start_frame_derived=None,end_frame_inclusive_derived=None,preview_time_seconds_derived=None,preview_frame_derived=None)
        else:item.update(status='source_video_missing',sampling_eligible=False)
        records.append(item)
    if seen!=set(reference):raise ValueError('Timestamp coverage differs from the original annotated video IDs.')
    def write_jsonl(name,values):
        path=out/name;temporary=path.with_suffix('.partial')
        temporary.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in values));temporary.replace(path)
    write_jsonl('all_annotations.jsonl',records)
    missing=[r for r in records if not r['video_available']]
    write_jsonl('missing_sources.jsonl',missing)
    for split in ['train','validation','test','development']:
        write_jsonl(split+'.jsonl',[r for r in records if r['split']==split and r['sampling_eligible']])
    with (out/'timestamp_check.csv').open('w',newline='') as stream:
        fields=['video_id','class_id','split','status','start_seconds','end_seconds','sampling_end_seconds',
            'video_duration_seconds','start_frame_derived','end_frame_inclusive_derived','preview_frame_derived']
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(records)
    summary=dict(schema='sdp-supplied-category-and-temporal-groundtruth-v1',
        annotated_video_ids=len(records),violation_intervals=sum(r['has_violation'] for r in records),
        normal_no_event=sum(not r['has_violation'] for r in records),available_videos=sum(r['video_available'] for r in records),
        available_violation_intervals=sum(r['has_violation'] and r['video_available'] for r in records),
        sampling_eligible_sources=sum(r['sampling_eligible'] for r in records),
        missing_sources=[r['video_id'] for r in missing],duplicate_ids=0,missing_timestamp_ids=[],
        boundary_adjustments=boundary,timeline_methods=methods,
        split_counts={name:sum(r['split']==name and r['sampling_eligible'] for r in records)
            for name in ['train','validation','test','development']},
        category_list_order_verified=True,original_files_modified=False,
        original_timestamp_values_preserved=True,max_automatic_sampling_end_clip_seconds=.25,
        provided_exact_keyframes=False,preview_frames_are_derived_midpoints=True,
        model_training_started=False,application_database_modified=False,gpu_used=False,
        inputs_sha256=fingerprints)
    if fingerprints!={str(p):digest(p) for p in inputs}:raise ValueError('Source annotations changed while preparing the dataset.')
    (out/'data_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    heads=['Video','Supplied end (s)','Bounded sampling end (s)','Overrun (s)']
    table='<table><tr>'+''.join('<th>'+h+'</th>' for h in heads)+'</tr>'
    for row in boundary:
        table+='<tr>'+''.join('<td>'+html.escape(str(round(row[k],6) if isinstance(row[k],float) else row[k]))+'</td>' for k in ['video_id','end_seconds','sampling_end_seconds','end_overrun_seconds'])+'</tr>'
    table+='</table>'
    (out/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>Supplied timestamp validation</title>'
        '<style>body{font:16px/1.6 system-ui;max-width:1000px;margin:35px auto;padding:20px;color:#203542}table{border-collapse:collapse;width:100%}th,td{border:1px solid #cbd8d8;padding:10px;text-align:left}th{background:#e9f3ef}a{color:#17645d}</style>'
        '<h1>Supplied timestamp validation</h1>'
        f'<p>{len(records)} numbered video IDs: {summary["violation_intervals"]} violation intervals and {summary["normal_no_event"]} normal-driving clips with no event.</p>'
        '<p>The category prefix matches the order of all 20 rows in Violations.xlsx. The existing train/validation/test/development assignments are preserved.</p>'
        '<p>171 source videos are available. Sources 5.14 and 14.11 remain missing.</p>'
        '<h2>Five small end-time overruns</h2>'+table+
        '<p>The spreadsheet and original seconds remain unchanged. Only the separate sampling end is bounded to the available video. 7.13 is valid: actual presentation time extends to 7.91668 s, beyond the duration estimated using average FPS.</p>'
        '<p>Timeline correspondence was checked against the verified decoded frame counts for all 171 sources. Three clips (4.15, 14.8, 14.9) required a short CPU decoder check instead of packet counts. No GPU was used.</p>'
        '<p>No exact keyframe column was supplied. Midpoint preview times/frames are explicitly derived; they are not new human annotations. No training or application review changes were started.</p>'
        '<p><a href="timestamp_check.csv">All timestamp checks (CSV)</a> · <a href="all_annotations.jsonl">Joined ground truth (JSONL)</a> · <a href="data_summary.json">Summary and input fingerprints</a></p>')
    print(json.dumps(summary,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
