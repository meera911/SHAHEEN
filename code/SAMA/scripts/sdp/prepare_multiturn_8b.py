#!/usr/bin/env python3
"""Validate supplied five-turn conversations and prepare source-separated 8B adaptation splits."""
import collections
import hashlib
import json
import re
from pathlib import Path

SDP = Path(__file__).resolve().parents[3]
OUT = SDP / 'SDP-sama/multiturn_8b'


def main():
    OUT.mkdir(exist_ok=True)
    source = SDP / 'Annotations/SAMA_MultiTurn_Annotations-2.jsonl'
    records = json.loads((SDP / 'SDP-sama/dataset.json').read_text())['videos']
    normalize = lambda text: re.sub(r'\s+', '', str(text))
    videos = {normalize(row['video_id']): row for row in records}
    old = {}
    for split in ['train', 'validation', 'development']:
        for line in (SDP / 'SDP-sama/adaptation' / (split + '.jsonl')).read_text().splitlines():
            row = json.loads(line)
            old[normalize(row['video_id'])] = (split, row['source_video_sha256'])
    validation = sorted((key for key, (split, _) in old.items() if split == 'validation'),
        key=lambda key: hashlib.sha256(('shaheen-heldout-v1:' + old[key][1]).encode()).hexdigest())
    test = set(validation[::2])
    splits = collections.defaultdict(list)
    missing = []
    for line in source.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line); key = normalize(row['video_id'])
        if key not in videos:
            missing.append(row['video_id']); continue
        video = videos[key]
        assert Path(video['video']).is_file()
        messages = row['messages']
        assert len(messages) == 10 and all(m['role'] == ('user' if i % 2 == 0 else 'assistant') and m['content'].strip() for i, m in enumerate(messages))
        split, digest = old[key]
        if key in test:
            split = 'test'
        # Penalty turn is reserved for database retrieval; it is not memorized in adapter weights.
        prepared = dict(id=row['id'], video_id=video['video_id'], video=video['video'],
            source_video_sha256=digest, class_id='SDP-' + key.split('.')[0].zfill(2),
            frame_count=video['frame_count'], fps=video['fps'], messages=messages[:8],
            retrieval_qa=messages[8:], split=split, temporal_annotation=None)
        splits[split].append(prepared)
    hashes = {split: {r['source_video_sha256'] for r in rows} for split, rows in splits.items()}
    for a in hashes:
        for b in hashes:
            if a != b:
                assert not hashes[a] & hashes[b], 'Source leakage between splits'
    for split, rows in splits.items():
        (OUT / (split + '.jsonl')).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    summary = dict(model='SAMA-8B', source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        matched_videos=sum(map(len, splits.values())), missing_video_ids=missing,
        splits={s: dict(videos=len(rows), supervised_answers=4*len(rows)) for s, rows in splits.items()},
        penalty_supervision='Retrieved from Violations.xlsx; excluded from trainable answer targets',
        temporal_supervision='Not supplied; reviewer start/end/key-frame annotations are required',
        caveats=['Byte-identical sources are separated by split; near-duplicate recordings need manual grouping.',
            'Rare classes with only one source do not have independent class-specific test coverage.'])
    (OUT / 'data_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
