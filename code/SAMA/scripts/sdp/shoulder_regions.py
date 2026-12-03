"""Evaluate individually calibrated shoulders and painted islands with shared vehicle tracks."""
from pathlib import Path

import numpy as np

from shoulder_pass_geometry import OVERLAP, calibrated_rows, check_calibration, summarize
from shoulder_vehicle_tracks import extract, vehicle_model

MAX_REGIONS = 8


def region_list(calibration):
    if not isinstance(calibration, dict):
        raise ValueError('Enter a camera calibration.')
    items = calibration.get('regions', [calibration])
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_REGIONS:
        raise ValueError(f'Choose between one and {MAX_REGIONS} regions.')
    normalized = []
    for i, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise ValueError('Each region needs two boundaries.')
        name = item.get('name', f'Region {i}')
        if not isinstance(name, str) or not name.strip() or len(name) > 64:
            raise ValueError('Give each region a name of up to 64 characters.')
        name = name.strip()
        if any(r['name'].casefold() == name.casefold() for r in normalized):
            raise ValueError('Use a different name for each region.')
        kind = item.get('kind', 'shoulder')
        if kind not in ('shoulder', 'island'):
            raise ValueError('Select shoulder or painted island.')
        check_calibration(item)
        limit = item.get('lane_limit', [])
        if not isinstance(limit, list):
            raise ValueError('The traffic-lane limit must be a list of points.')
        if limit:
            if kind != 'shoulder':
                raise ValueError('A traffic-lane limit applies to a shoulder.')
            check_calibration(dict(item, outer=limit, side='right' if item['side']=='left' else 'left'))
        normalized.append(dict(name=name, kind=kind, side=item['side'], direction=item['direction'],
                               edge=item['edge'], outer=item['outer'], lane_limit=limit))
    return normalized


def measurements(video, raw, regions):
    # Use the original camera alignment and lower-mask calculations for score comparability.
    # Multiple areas share each detected vehicle's identity for the entire video.
    panels = [calibrated_rows(video, raw, region) for region in regions]
    width, height = raw['size']
    for frame_rows in zip(*panels):
        occupied = {o['track'] for row in frame_rows for o in row['vehicles'] if o['overlap'] >= OVERLAP}
        for region, row in zip(regions, frame_rows):
            limit = region['lane_limit']
            for obj in row['vehicles']:
                if not obj['lane']:
                    continue
                if obj['track'] in occupied:
                    obj['lane'] = False
                elif limit:
                    y = obj['y']/height
                    xs, ys = zip(*limit)
                    boundary = np.interp(y, ys, xs)*width
                    obj['lane'] = bool(ys[0] <= y <= ys[-1] and
                                       (obj['x'] < boundary if region['side']=='left' else obj['x'] > boundary))
    return panels


def merge_events(events):
    """Group overlapping sightings of the same maneuver and retain one actual evidence sequence."""
    groups = {}
    for event in sorted(events, key=lambda e:e['first']):
        segments = groups.setdefault((event['actor'], event.get('peer')), [])
        if segments and event['first'] <= segments[-1][1]:
            segment = segments[-1]
            segment[1] = max(segment[1], event['last'])
            segment[0]['regions'].append(event['region'])
        else:
            segments.append([dict(event, regions=[event['region']]), event['last']])
    result = [segment[0] for segments in groups.values() for segment in segments]
    for event in result:
        event['regions'] = sorted(set(event['regions']))
    return sorted(result, key=lambda e:(e['first'],e['evidence'],e['actor']))


def summarize_regions(regions, panels, fps, stride):
    per_region = []
    passes, incursions, islands = [], [], []
    for i, (region, rows) in enumerate(zip(regions, panels)):
        result = summarize(rows, region['direction'], fps, stride)
        result.update(name=region['name'], kind=region['kind'], region=i)
        for event in result['incursions']+result['passes']:
            event['region'] = i
        if region['kind'] == 'island':
            islands.extend(result['incursions'])
            result['passes'] = []
            result['state'] = 'island_occupancy' if result['incursions'] else (
                'no_occupancy_observed' if result['state']=='no_pass_observed' else 'insufficient_evidence')
        else:
            passes.extend(result['passes'])
            incursions.extend(result['incursions'])
        per_region.append(result)
    shoulders = [r for r in per_region if r['kind']=='shoulder']
    if passes:
        state = 'pass_candidate'
    elif incursions:
        state = 'shoulder_occupancy'
    elif shoulders and all(r['state']=='no_pass_observed' for r in shoulders):
        state = 'no_pass_observed'
    else:
        state = 'insufficient_evidence'
    return dict(state=state, samples=per_region[0]['samples'], aligned=per_region[0]['aligned'],
                fps=fps,stride=stride,regions=per_region,passes=merge_events(passes),
                incursions=merge_events(incursions),islands=merge_events(islands))


def analyze_regions(video, calibration, raw=None):
    regions = region_list(calibration)
    if raw is None:
        raw = extract(Path(video), vehicle_model())
    panels = measurements(video,raw,regions)
    return summarize_regions(regions,panels,raw['fps'],raw['stride']), panels, regions
