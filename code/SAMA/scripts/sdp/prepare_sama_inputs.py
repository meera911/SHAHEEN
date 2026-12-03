#!/usr/bin/env python3
"""Export caption references and mask availability for accident understanding."""
import csv
import json
from pathlib import Path

import openpyxl
from prepare_dataset import SDP, video_id


def clean(value):
    return ' '.join(str(value).split()) if value is not None else ''


def main():
    inventory = json.loads((SDP / 'reports/dataset_inventory.json').read_text())
    verified_file = SDP / 'reports/mask_run_inventory_2026-11-22.json'
    verified = {v['video_id']: v for v in json.loads(verified_file.read_text())['videos']} if verified_file.exists() else {}
    workbook = SDP / 'SDP/SDP/SDP-captiona.xlsx'
    wb = openpyxl.load_workbook(workbook, read_only=True, data_only=True)
    captions, duplicates = {}, []
    for row_number, row in enumerate(wb.active.iter_rows(values_only=True), 1):
        raw_id = clean(row[0])
        if not raw_id or raw_id.lower().startswith('video'):
            continue
        try:
            name = video_id(Path(raw_id + '.xml'))
        except ValueError:
            continue
        item = dict(video_id=name, violation_type=clean(row[1]), caption=clean(row[2]),
                    stated_duration=clean(row[3]), stated_frames=clean(row[4]), source_row=row_number)
        if name in captions:
            duplicates.append(dict(video_id=name, rows=[captions[name]['source_row'], row_number]))
        captions[name] = item
    records = []
    for item in inventory['videos']:
        if 'video' not in item:
            continue
        record = {k: item[k] for k in ['video_id', 'video', 'boxes', 'masks', 'width', 'height',
                                        'frame_count', 'fps', 'tracks', 'expected_masks']}
        decoded = verified.get(item['video_id'], {})
        if decoded.get('video_sha256') == item.get('video_sha256') and 'decoded_frames' in decoded:
            record['declared_frame_count'] = record['frame_count']
            record['frame_count'] = decoded['decoded_frames']
            record['frame_count_source'] = 'verified_full_decode'
        record['reference'] = captions.get(item['video_id'])
        manifest = Path(item['masks']) / 'manifest.csv'
        count = 0
        if manifest.exists():
            with manifest.open(newline='') as stream:
                count = sum(1 for _ in csv.DictReader(stream))
        record['available_manifest_rows'] = count
        record['mask_status'] = 'complete' if count == item['expected_masks'] else 'pending'
        records.append(record)
    destination = SDP / 'SDP-sama'
    destination.mkdir(exist_ok=True)
    result = dict(caption_source=str(workbook), caption_count=len(captions), duplicate_caption_ids=duplicates,
                  matched_references=sum(bool(r['reference']) for r in records), videos=records,
                  note='References are for evaluation; they are not passed to the model.')
    (destination / 'dataset.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    (SDP / 'reports/caption_inventory.json').write_text(json.dumps(dict(
        source=str(workbook), captions=list(captions.values()), duplicates=duplicates,
        videos_without_caption=[r['video_id'] for r in records if not r['reference']],
        captions_without_matched_video=sorted(set(captions) - {r['video_id'] for r in records})), indent=2) + '\n')
    print(f"Exported {len(records)} videos; {result['matched_references']} have caption references; {len(duplicates)} duplicate caption IDs")


if __name__ == '__main__':
    main()
