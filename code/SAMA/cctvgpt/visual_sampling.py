"""Select source frames and five dense image anchors for evidence-conditioned model chat."""
import math


def reviewer_window(event, record):
    if not event or event.get('source') != 'reviewer':
        return None
    first, last, key = (event.get(k) for k in ('start_frame', 'end_frame', 'key_frame'))
    if first is None and event.get('start_time') is not None and event.get('end_time') is not None:
        fps = record['fps']
        first = max(0, math.floor(event['start_time'] * fps + 1e-8))
        last = min(record['frame_count'] - 1, math.ceil(event['end_time'] * fps - 1e-8) - 1)
    if first is None and last is None and key is not None:
        first = last = key
    if first is None or last is None:
        return None
    return dict(first=first, last=last, key_frame=key, source='reviewer', detection_id=event['id'])


def uniform(first, last, size):
    if size == 1:
        return [first]
    step = (last-first)/(size-1)
    return [round(first+i*step) for i in range(size-1)] + [last]


def evidence_samples(count, window):
    """Use up to 24 samples inside the interval and local context for the remaining 32 slots."""
    if count <= 0:
        raise ValueError('Video has no decodable frames.')
    if window is None:
        indices = sorted(set(uniform(0, count-1, 32)))
        return indices, None
    if not isinstance(window, dict):
        raise ValueError('Invalid visual evidence interval.')
    first, last = window.get('first'), window.get('last')
    if type(first) is not int or type(last) is not int or not 0 <= first <= last < count:
        raise ValueError('Visual evidence interval is outside this video.')
    anchor = window.get('key_frame')
    if anchor is None:
        anchor = (first + last) // 2
    if type(anchor) is not int or not first <= anchor <= last:
        raise ValueError('Visual evidence key frame is outside its interval.')

    budget = min(32, count)
    inside = uniform(first,last,min(24,last-first+1))
    if anchor not in inside:
        nearest = min(range(1,len(inside)-1), key=lambda i:abs(inside[i]-anchor))
        inside[nearest] = anchor
    chosen = set(inside)
    # Spread context over a short region around each endpoint. At the start or end
    # of a clip, transfer the unused context budget to the side that exists.
    needed = budget-len(chosen)
    left = min(first, needed//2)
    right = min(count-1-last, needed-left)
    left = min(first, needed-right)
    radius = max(needed, (last-first+1)//3)
    if left:
        chosen.update(uniform(max(0,first-radius),first-1,left))
    if right:
        chosen.update(uniform(last+1,min(count-1,last+radius),right))
    # The interval may cover the entire clip. Fill its largest unsampled gaps.
    while len(chosen) < budget:
        ordered = sorted(chosen)
        a,b = max(zip(ordered,ordered[1:]), key=lambda pair:pair[1]-pair[0])
        chosen.add((a+b)//2)
    indices = sorted(chosen)

    # The exact frame remains a dense patch image. The ends preserve direction of motion.
    dense_frames = {first, anchor, last}
    limit = min(5, len(indices))
    while len(dense_frames) < limit:
        candidates = [i for i in inside if i not in dense_frames]
        if candidates:
            dense_frames.add(max(candidates,key=lambda i:min(abs(i-j) for j in dense_frames)))
        else:
            # Sub-five-frame intervals draw nearby context first.
            dense_frames.add(min((i for i in indices if i not in dense_frames),key=lambda i:abs(i-anchor)))
    return indices, [indices.index(i) for i in sorted(dense_frames)]
