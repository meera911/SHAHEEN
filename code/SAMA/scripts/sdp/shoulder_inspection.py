"""SHAHEEN runtime inspection of calibrated shoulders and relative vehicle motion."""
from shoulder_pass_motion import additional_passes
from shoulder_regions import measurements, merge_events, region_list, summarize_regions
from shoulder_track_continuity import reconcile_tracks


def summarize_inspection(regions, panels, fps, stride):
    result=summarize_regions(regions,panels,fps,stride)
    for calibration,region,rows in zip(regions,result['regions'],panels):
        if region['kind']!='shoulder':
            continue
        for event in region['passes']:
            event['motion_basis']='behind_to_ahead'
        completions=additional_passes(rows,calibration['direction'],fps,stride,region['passes'])
        for event in completions:
            event['region']=region['region']
        region['passes'].extend(completions)
        if completions and all(e['motion_basis']=='alongside_to_clear' for e in region['passes']):
            region['state']='passing_completion'
    result['passes']=merge_events([e for region in result['regions'] for e in region['passes']])
    if result['passes']:
        result['state']='pass_candidate' if any(e['motion_basis']=='behind_to_ahead' for e in result['passes']) else 'passing_completion'
    return result


def inspect(video, calibration, raw):
    raw,links=reconcile_tracks(raw)
    regions=region_list(calibration)
    panels=measurements(video,raw,regions)
    result=summarize_inspection(regions,panels,raw['fps'],raw['stride'])
    result.update(method='shoulder_motion_v3',track_links=links)
    return result, panels, regions, raw
