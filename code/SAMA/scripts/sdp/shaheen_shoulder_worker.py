"""CPU worker for per-analysis, camera-calibrated shoulder evidence in SHAHEEN."""
import json
import sys
from pathlib import Path

import cv2

from shoulder_regions import region_list
from shoulder_inspection import inspect
from shoulder_pass_evidence import overlay
from shoulder_vehicle_tracks import extract, vehicle_model
from test_sama_videos import save_json


def run(spec):
    c=spec['calibration']
    region_list(c)
    folder=Path(spec['result']).parent
    progress=Path(spec['progress'])
    save_json(progress,dict(stage='Loading CPU vehicle-mask model'))
    model=vehicle_model()
    n=0
    def update(module,inputs,output):
        nonlocal n
        n+=1
        if n==1 or n%8==0:save_json(progress,dict(stage=f'Extracted vehicle masks on {n} sampled frames'))
    handle=model.register_forward_hook(update)
    try:
        raw=extract(spec['source'],model)
    finally:
        handle.remove()
    save_json(progress,dict(stage='Measuring shoulder occupancy and passing motion'))
    write_evidence(spec['source'],c,raw,folder)


def write_evidence(source,c,raw,folder):
    """Save current runtime measurements and their region-scoped images from raw detections."""
    result,panels,regions,raw=inspect(source,c,raw)
    image_frames=set()
    for i,(region,summary,rows) in enumerate(zip(regions,result['regions'],panels)):
        # A passing episode already provides the representative evidence for its occupancy interval.
        events=list(summary['passes'])
        for e in summary['incursions']:
            if not any(p['actor']==e['actor'] and e['first']<=p['first']<=p['last']<=e['last'] for p in summary['passes']):
                events.append(e)
        examples=[]
        for j,event in enumerate(events or [{}]):
            anchor=event['evidence'] if event else max(rows,key=lambda row:len(row['vehicles']))['frame']
            frames=sorted({event.get('first',anchor),anchor,event.get('last',anchor)})
            for f in frames:
                im=overlay(source,raw,rows,region,f,event)
                if not cv2.imwrite(str(folder/f'region-{i}-event-{j}-frame-{f}.jpg'),im):
                    raise ValueError('Cannot save region evidence')
            image_frames.update(frames)
            examples.append(dict(**event,images=frames))
        summary['examples']=examples
    result['images']=sorted(image_frames)
    save_json(folder/'result.json',result)
    return result


if __name__=='__main__':
    if sys.argv[1]=='check':
        try:region_list(json.load(sys.stdin))
        except (ValueError,TypeError,AttributeError) as exc:
            print(str(exc));sys.exit(1)
    else:
        spec=json.loads(Path(sys.argv[1]).read_text())
        try:run(spec)
        except Exception as exc:
            save_json(Path(spec['result']),dict(error=str(exc)))
            raise
