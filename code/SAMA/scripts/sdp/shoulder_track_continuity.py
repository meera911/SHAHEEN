"""Reconcile unambiguous adjacent track fragments from saved vehicle detections."""
from collections import defaultdict
from math import hypot


def _iou(a,b):
    intersection = max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    area_a = (a[2]-a[0])*(a[3]-a[1])
    area_b = (b[2]-b[0])*(b[3]-b[1])
    union = area_a+area_b-intersection
    return intersection/union if union > 0 else 0.


def _center(box):
    return (box[0]+box[2])/2, (box[1]+box[3])/2


def _motion_error(source, earlier, destination):
    # The earlier support observation is two samples away. Extrapolate a single step.
    x,y = _center(source)
    ex,ey = _center(earlier)
    tx,ty = _center(destination)
    return hypot((x+(x-ex)/2-tx)/max(1,source[2]-source[0]),
                 (y+(y-ey)/2-ty)/max(1,source[3]-source[1]))


def _unambiguous(a,b,old_objects,new_objects):
    box_a,box_b = a['box'],b['box']
    overlap = _iou(box_a,box_b)
    if overlap < .60 or a['kind']!=b['kind']:
        return False
    # Include surviving tracks and overlapping duplicate detections as competitors.
    others = [_iou(box_a,v['box']) for v in new_objects if v is not b]
    others.extend(_iou(box_b,v['box']) for v in old_objects if v is not a)
    return max(others,default=0.) < overlap-.20


def reconcile_tracks(raw):
    """Return an independent set of track labels plus link evidence, preserving all input masks.

    Only link the last observation of a finished track to the first observation of a new
    track in the very next sampled frame. Both sides require three consecutive observations.
    """
    rows = raw['observations']
    stride = raw['stride']
    histories = defaultdict(list)
    for i,row in enumerate(rows):
        for vehicle in row['vehicles']:
            histories[vehicle['track']].append((i,vehicle))
    starts,ends = defaultdict(list),defaultdict(list)
    for sequence in histories.values():
        if len(sequence)<3:
            continue
        for support, grouped, boundary in [(sequence[:3],starts,0),(sequence[-3:],ends,2)]:
            first,last=support[0][0],support[-1][0]
            if last-first==2 and rows[last]['frame']-rows[first]['frame']==2*stride:
                grouped[support[boundary][0]].append(support)
    aliases = {}
    links = []
    for step in sorted(ends):
        incoming = starts.get(step+1,[])
        if not incoming or rows[step+1]['frame']-rows[step]['frame']!=stride:
            continue
        for old in ends[step]:
            a=old[-1][1]
            for new in incoming:
                b=new[0][1]
                if not _unambiguous(a,b,rows[step]['vehicles'],rows[step+1]['vehicles']):
                    continue
                if max(_motion_error(a['box'],old[0][1]['box'],b['box']),
                       _motion_error(b['box'],new[-1][1]['box'],a['box']))>.30:
                    continue
                old_id,new_id=a['track'],b['track']
                canonical=aliases.get(old_id,old_id)
                aliases[new_id]=canonical
                links.append(dict(previous=old_id,following=new_id,canonical=canonical,
                                  last_frame=rows[step]['frame'],first_frame=rows[step+1]['frame'],
                                  box_iou=round(_iou(a['box'],b['box']),3)))
    revised_rows = [dict(row,vehicles=[dict(v,track=aliases.get(v['track'],v['track']))
                                       for v in row['vehicles']]) for row in rows]
    return dict(raw,observations=revised_rows),links
