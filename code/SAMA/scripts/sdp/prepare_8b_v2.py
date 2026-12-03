#!/usr/bin/env python3
"""Prepare balanced monitoring and a fresh source-separated split for a new 8B experiment."""
import collections
import hashlib
import json
from pathlib import Path

from resume_work import SDP
from test_sama_videos import save_json

OLD = SDP/'SDP-sama/multiturn_8b'
OUT = SDP/'SDP-sama/multiturn_8b_v2'


def main():
    OUT.mkdir(exist_ok=True)
    all_rows=[];previously_inspected=set()
    for split in ['train','validation','test','development']:
        data=[json.loads(line) for line in (OLD/(split+'.jsonl')).read_text().splitlines()]
        all_rows.extend(data)
        if split in ['test','development']:
            previously_inspected.update(row['source_video_sha256'] for row in data)
    groups=collections.defaultdict(list);splits=collections.defaultdict(list)
    for row in all_rows:
        if row['source_video_sha256'] in previously_inspected:
            splits['development'].append(row)
        else:
            groups[row['class_id']].append(row)
    coverage={}
    for category,records in sorted(groups.items()):
        records.sort(key=lambda r:hashlib.sha256(('shaheen-v2-fresh:'+r['source_video_sha256']).encode()).hexdigest())
        count=len(records)
        if count>=4:
            splits['test'].append(records.pop(0))
        if len(records)>=3:
            splits['validation'].append(records.pop(0))
        splits['train'].extend(records)
        coverage[category]=dict(available_after_development=count,training=len(records))
    seen={}
    for split,data in splits.items():
        for row in data:
            digest=row['source_video_sha256']
            if digest in seen and seen[digest]!=split:
                raise ValueError('A source crossed split boundaries')
            seen[digest]=split
            row['split']=split
        data.sort(key=lambda r:tuple(int(x.strip()) for x in r['video_id'].split('.')))
        (OUT/(split+'.jsonl')).write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in data))
    val={r['class_id'] for r in splits['validation']}
    assert {'SDP-18','SDP-19'}<=val
    summary=dict(model='SAMA-8B',initialization='Fresh original base weights; no v1 adapter continuation',
        previous_inspected_sources='All v1 test and development sources are development-only here',
        source_annotation_sha256=json.loads((OLD/'data_summary.json').read_text())['source_sha256'],
        splits={key:dict(videos=len(value),classes=dict(collections.Counter(r['class_id'] for r in value))) for key,value in splits.items()},
        validation_includes_normal_driving=True,fresh_test_contains_previous_inspected_sources=False,
        temporal_labels_supplied=False,coverage=coverage,
        limitations=['Some rare classes have too few independent videos for validation or test coverage.',
            'Fresh test is unseen by v2 adapter training; v2 must initialize from the original checkpoint.',
            'Video-byte separation does not identify near-duplicate recordings.'])
    save_json(OUT/'data_summary.json',summary)
    print(json.dumps(summary['splits'],indent=2))


if __name__=='__main__':main()
