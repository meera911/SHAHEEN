#!/usr/bin/env python3
"""Export video-level supervision and deterministic splits for SDP adaptation."""
import collections
import hashlib
import json
from pathlib import Path

SDP = Path(__file__).resolve().parents[3]
PROMPT = ('<video> Describe the visible driving behavior and sequence of events. '
          'Explain how road users or objects move and interact. State only what is visible.')
REVIEWED = {'6. 6', '1. 2', '14. 1'}


def main():
    records = json.loads((SDP / 'SDP-sama/dataset.json').read_text())['videos']
    audit = {x['video_id']: x for x in json.loads(
        (SDP / 'reports/mask_run_inventory_2026-11-22.json').read_text())['videos']}
    groups = collections.defaultdict(list)
    for row in records:
        if not row['reference']['caption'].strip() or row['mask_status'] != 'complete':
            raise ValueError(f"Incomplete inputs: {row['video_id']}")
        source = audit[row['video_id']]
        if Path(row['video']).resolve() != Path(source['video']).resolve():
            raise ValueError(f"Audited video path changed: {row['video_id']}")
        groups[source['video_sha256']].append(row)
    by_category = collections.defaultdict(list)
    splits = dict(train=[], validation=[], development=[])
    for digest, group in groups.items():
        labels = {r['reference']['violation_type'] for r in group}
        if len(labels) != 1:
            raise ValueError('Identical video bytes have conflicting categories; review their captions')
        if any(r['video_id'] in REVIEWED for r in group):
            splits['development'].append((digest, group))
        else:
            by_category[next(iter(labels))].append((digest, group))
    for category, items in sorted(by_category.items()):
        items.sort(key=lambda pair: hashlib.sha256(('sdp-adapt-v1:' + pair[0]).encode()).hexdigest())
        validation_count = min(len(items) - 2, max(1, round(len(items) * 0.2))) if len(items) >= 3 else 0
        splits['validation'].extend(items[:validation_count])
        splits['train'].extend(items[validation_count:])
    output = SDP / 'SDP-sama/adaptation'
    output.mkdir(exist_ok=True)
    summary = {}
    split_hashes = {}
    for split, items in splits.items():
        exported = []
        split_hashes[split] = {digest for digest, group in items}
        for digest, group in items:
            for row in group:
                exported.append(dict(video_id=row['video_id'], video=row['video'],
                    source_video_sha256=digest, masks=row['masks'], tracks=row['tracks'],
                    frame_count=row['frame_count'], fps=row['fps'],
                    category=row['reference']['violation_type'],
                    messages=[dict(role='user', content=PROMPT),
                              dict(role='assistant', content=row['reference']['caption'])],
                    supervision_scope='video', mask_track_captions_available=False))
        exported.sort(key=lambda row: row['video_id'])
        (output / (split + '.jsonl')).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in exported))
        summary[split] = dict(videos=len(exported), hash_groups=len(items),
            categories=dict(collections.Counter(r['category'] for r in exported)))
    assert not (split_hashes['train'] & split_hashes['validation'] or
                split_hashes['train'] & split_hashes['development'] or
                split_hashes['validation'] & split_hashes['development'])
    report = dict(state='adaptation_data_prepared', total_videos=len(records), splits=summary,
        instruction=PROMPT, reference_used_in_input=False, split_seed='sdp-adapt-v1',
        notes=[
            'The three inspected pilot videos are development examples, excluded from validation.',
            'Byte-identical source videos stay in the same split; near-duplicate videos are not detected.',
            'Captions supervise the whole clip. They are not copied onto individual mask tracks.',
            'Categories with fewer than three remaining video groups are kept in training.',
            'Validation is for model selection; no independent test score has been established.',
            'These are adaptation manifests. A training loader and bounded GPU trial are still required.'
        ])
    (output / 'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({split: data['videos'] for split, data in summary.items()}))


if __name__ == '__main__':
    main()
