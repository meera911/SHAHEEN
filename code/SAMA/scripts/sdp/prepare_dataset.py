#!/usr/bin/env python3
"""Audit the SDP delivery and add canonical links without moving source files."""
import argparse
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

SDP = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(SDP))
from generate_box_masks import load_boxes


def video_id(path):
    match = re.fullmatch(r"\s*(\d+)\s*[. ]\s*(\d+)\s*", path.stem)
    if not match:
        raise ValueError(f"Unrecognized sample name: {path}")
    return f"{int(match[1])}. {int(match[2])}"


def order(name):
    return tuple(map(int, re.findall(r"\d+", name)))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def probe(path, decode=False):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        result = dict(width=int(cap.get(3)), height=int(cap.get(4)),
                      frame_count=int(cap.get(7)), fps=cap.get(5))
        if decode:
            count = 0
            while cap.grab():
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    raise ValueError(f"Cannot decode {path}, frame {count}")
                if frame.shape[:2] != (result['height'], result['width']):
                    raise ValueError(f"Changing frame size in {path}")
                count += 1
            result['decoded_frames'] = count
            if count != result['frame_count']:
                result['declared_frame_count'] = result['frame_count']
                result['frame_count'] = count
        return result
    finally:
        cap.release()


def link(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        if not target.exists() or digest(source) != digest(target):
            raise ValueError(f"Existing destination differs: {target}")
    else:
        target.symlink_to(source.resolve())


def mask_coverage(directory, frames, width, height, scale):
    manifest = directory / 'manifest.csv'
    rows = {}
    if manifest.exists():
        with manifest.open(newline='') as stream:
            for row in csv.DictReader(stream):
                try:
                    rows[(int(row['frame']), int(row['track_id']))] = row
                except (KeyError, ValueError, TypeError):
                    continue
    valid = 0
    low_score = empty = 0
    for boxes in frames.values():
        for box in boxes:
            row = rows.get((box.frame, box.track_id))
            if row is None:
                continue
            try:
                expected = tuple(v * scale[i % 2] for i, v in enumerate(box.xyxy))
                actual = tuple(float(row[k]) for k in ('xtl', 'ytl', 'xbr', 'ybr'))
                if row['label'] != box.label or not np.allclose(expected, actual, atol=0.02):
                    continue
                mask = cv2.imread(str(directory / row['mask']), cv2.IMREAD_GRAYSCALE)
                if mask is None or mask.shape != (height, width):
                    continue
                if not np.all((mask == 0) | (mask == 255)):
                    continue
                pixels = int(np.count_nonzero(mask))
                if pixels != int(row['foreground_pixels']):
                    continue
                valid += 1
                empty += pixels == 0
                low_score += float(row['sam_score']) < 0.5
            except (KeyError, ValueError, TypeError):
                continue
    return valid, empty, low_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=SDP)
    parser.add_argument('--delivery', type=Path)
    parser.add_argument('--organize', action='store_true')
    parser.add_argument('--decode', action='store_true', help='Decode every frame to check video integrity')
    args = parser.parse_args()
    root = args.root.resolve()
    delivery = (args.delivery or root / 'SDP/SDP').resolve()
    videos = defaultdict(list)
    annotations = {}
    for path in sorted((delivery / 'SDP-Dataset').iterdir()):
        if path.suffix.lower() in {'.mp4', '.mov', '.avi', '.mkv'}:
            videos[video_id(path)].append(path)
    for path in sorted((delivery / 'SDP-videos-boxing').glob('*.xml')):
        name = video_id(path)
        if name in annotations:
            raise ValueError(f'Duplicate annotations for {name}')
        annotations[name] = path
    records = []
    for name in sorted(set(videos) | set(annotations), key=order):
        record = dict(video_id=name, annotation=str(annotations.get(name, '')),
                      sources=[str(p) for p in videos[name]], status='pending')
        records.append(record)
        if name not in annotations:
            record['status'] = 'missing_annotation'
            continue
        xml = annotations[name]
        w, h, frames = load_boxes(xml)
        record.update(annotation_width=w, annotation_height=h,
                      annotated_frames=len(frames), expected_masks=sum(map(len, frames.values())),
                      tracks=sorted({b.track_id for bs in frames.values() for b in bs}),
                      labels=sorted({b.label for bs in frames.values() for b in bs}))
        if not videos[name]:
            record['status'] = 'missing_video'
            continue
        candidates = []
        rejected = []
        for path in videos[name]:
            meta = probe(path)
            sx, sy = meta['width'] / w, meta['height'] / h
            if meta['frame_count'] <= max(frames, default=-1) or abs(sx - sy) > 1e-6:
                rejected.append(dict(path=str(path), reason='incompatible dimensions or frame count', **meta))
            else:
                candidates.append((path, meta))
        record['rejected_sources'] = rejected
        if len(candidates) != 1:
            record['status'] = 'ambiguous_video' if candidates else 'incompatible_video'
            continue
        video, meta = candidates[0]
        if args.decode:
            meta = probe(video, decode=True)
            if meta['frame_count'] <= max(frames, default=-1):
                record.update(meta, source_video=str(video), status='undecodable_annotated_frames')
                continue
        sx, sy = meta['width'] / w, meta['height'] / h
        record.update(meta, source_video=str(video), box_scale=[sx, sy],
                      video_sha256=digest(video), annotation_sha256=digest(xml))
        target_video = root / 'SDP-Dataset' / (name + video.suffix.lower())
        target_xml = root / 'SDP-videos-boxing' / (name + '.xml')
        if args.organize:
            link(video, target_video)
            link(xml, target_xml)
        record.update(video=str(target_video), boxes=str(target_xml),
                      masks=str(root / 'SDP-masks' / name))
        existing, empty, low_score = mask_coverage(root / 'SDP-masks' / name, frames,
                                                  meta['width'], meta['height'], (sx, sy))
        record.update(existing_masks=existing, pending_masks=record['expected_masks'] - existing,
                      empty_masks=empty, low_score_masks=low_score,
                      status='complete' if existing == record['expected_masks'] else 'ready')
        print(f"{name}: {record['status']}, {existing}/{record['expected_masks']} masks", flush=True)
    summary = dict(generated_at=datetime.now(timezone.utc).isoformat(), delivery=str(delivery),
                   video_ids=sum(bool(paths) for paths in videos.values()), annotation_ids=len(annotations),
                   matched_videos=sum(r['status'] in {'complete', 'ready'} for r in records),
                   decoded_videos=sum('decoded_frames' in r for r in records),
                   expected_masks=sum(r.get('expected_masks', 0) for r in records if r['status'] in {'complete', 'ready'}),
                   existing_masks=sum(r.get('existing_masks', 0) for r in records),
                   pending_masks=sum(r.get('pending_masks', 0) for r in records),
                   issues=[r for r in records if r['status'] not in {'complete', 'ready'}],
                   scaled_boxes=[r['video_id'] for r in records if r.get('box_scale', [1, 1]) != [1, 1]])
    reports = root / 'reports'
    reports.mkdir(exist_ok=True)
    (reports / 'dataset_inventory.json').write_text(json.dumps(dict(summary=summary, videos=records), indent=2) + '\n')
    fields = ['video_id', 'status', 'video', 'boxes', 'width', 'height', 'frame_count',
              'annotated_frames', 'expected_masks', 'existing_masks', 'pending_masks', 'empty_masks', 'low_score_masks']
    with (reports / 'dataset_inventory.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    (reports / 'mask_queue.txt').write_text(''.join(r['video_id'] + '\n' for r in records if r['status'] == 'ready'))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
