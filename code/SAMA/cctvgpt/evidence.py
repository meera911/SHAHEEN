"""Shared frame selection for the player, actual decoded images, and saved reports."""
from functools import lru_cache
import json
import math
from pathlib import Path

VISUAL_REVIEWS = Path(__file__).resolve().parents[2]/'reports/shaheen/root_cause_review_20261202/priority_review.jsonl'


@lru_cache(maxsize=2)
def _visual_reviews(content):
    rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    return {r['source_sha256']:r for r in rows if r.get('evidence_support')=='visible' and r.get('review_status')=='codex_visual_review_complete'}


def visual_review_frame(reference, record, imported, path=VISUAL_REVIEWS):
    if not reference.get('available') or not reference.get('has_violation'):
        return None
    try:
        row = _visual_reviews(path.read_bytes()).get(reference['source_sha256'])
        if not row or row['provided_category']!=reference['class_id'] or row['video_id']!=reference['video_id']:
            return None
        frame,track = row['review_anchor_frame'],row['responsible_track_id']
        if not reference['start_frame']<=frame<=reference['end_frame']:
            return None
        timestamp=reference['frame_timestamps'][frame]
        if abs(timestamp-row['review_anchor_seconds'])>.001 or not any(s['index']==frame and track in s['box_ids'] for s in row['sampled_frames']):
            return None
    except (OSError,ValueError,KeyError,TypeError,IndexError):
        return None
    native=False
    if imported and track in record.get('tracks',[]) and record.get('mask_root'):
        from PIL import Image
        mask=Path(record['mask_root'])/f'track_{track}'/f'frame_{frame:06d}.png'
        try:
            with Image.open(mask) as im:native=im.convert('L').getbbox() is not None
        except OSError:pass
    return dict(frame=frame,timestamp=timestamp,track_id=track,has_native_mask=native,
                kind='visual_review',label='Visually reviewed evidence frame (Codex)',human_verified=False)


def evidence_frames(record, event=None):
    count, fps = record['frame_count'], record['fps']
    if not event:
        return [dict(frame=0, timestamp=0, label='Video frame; no event frame has been established', kind='context')]
    key = event.get('key_frame')
    start, end = event.get('start_frame'), event.get('end_frame')
    if start is None and event.get('start_time') is not None:
        start = max(0, math.floor(event['start_time']*fps))
        end = min(count-1, math.ceil(event['end_time']*fps)-1)
    if key is None and start is None:
        return [dict(frame=0, timestamp=0, label='Video frame; reviewer has not marked an event frame', kind='context')]
    selected = []
    if start is not None:
        selected.append((max(0, start-max(1, round(fps*.5))), 'Before reviewer-marked interval', 'before'))
    selected.append((key if key is not None else (start+end)//2,
        'Reviewer-marked violation frame' if key is not None else 'Within reviewer-marked interval', 'key' if key is not None else 'within'))
    if end is not None:
        selected.append((min(count-1, end+max(1, round(fps*.5))), 'After reviewer-marked interval', 'after'))
    return [dict(frame=max(0,min(count-1,frame)), timestamp=max(0,min(count-1,frame))/fps, label=label, kind=kind)
        for frame,label,kind in selected]
