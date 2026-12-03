"""Benchmark raw-video shoulder occupancy and overtaking against supplied SDP references."""
import argparse
import base64
import json
from html import escape
from pathlib import Path

import cv2
from PIL import Image

from shoulder_pass_geometry import analyze, summarize, check_calibration
from shoulder_vehicle_tracks import cache_sources, digest, COUNT_METADATA_EXTRACTOR
from test_sama_videos import save_json

SDP=Path(__file__).resolve().parents[3]
OUT=SDP/'SDP-sama/shoulder_pass_geometry_v1'
# Frame-zero calibration points on a 240 by 135 display. Each line runs from image top to bottom.
# First curve is the shoulder-facing edge of the paint. Second curve follows the shoulder's outside limit.
SETUPS={
 '5.1':('left','up',[(23,7),(54,135)],[(4,7),(0,135)]),
 '5.2':('right','up',[(232,16),(213,23),(196,32),(180,47),(166,88),(151,134)],[(239,16),(224,30),(215,46),(217,134)]),
 '5.3':('left','up',[(76,5),(59,46),(34,134)],[(48,5),(1,70),(0,134)]),
 '5.4':('left','up',[(40,4),(54,47),(85,134)],[(34,4),(27,75),(22,134)]),
 '5.5':('right','up',[(72,12),(74,21),(122,51),(189,92),(239,124)],[(90,12),(99,22),(162,51),(239,91),(240,124)]),
 '5.6':('left','up',[(37,1),(62,134)],[(12,1),(0,134)]),
 '5.7':('left','up',[(28,3),(52,85),(66,135)],[(2,3),(0,135)]),
 '5.8':('left','up',[(37,1),(72,62),(111,134)],[(9,1),(18,134)]),
 '5.9':('left','up',[(52,10),(62,65),(75,134)],[(44,10),(32,65),(22,134)]),
 '5.10':('right','down',[(126,27),(103,69),(77,134)],[(133,27),(136,69),(143,134)]),
 '5.11':('left','up',[(15,14),(20,67),(26,134)],[(1,14),(0,134)]),
 '5.12':('left','up',[(43,15),(55,73),(69,134)],[(34,15),(31,134)]),
 '5.13':('left','up',[(54,8),(77,72),(103,134)],[(46,8),(44,134)]),
 '5.15':('left','up',[(32,1),(66,61),(110,134)],[(9,1),(18,134)]),
 '5.16':('left','up',[(51,1),(80,67),(113,134)],[(23,1),(21,134)]),
 '18.1':('left','up',[(8,3),(36,73),(61,134)],[(0,3),(0,134)]),
 '18.2':('left','up',[(17,2),(36,73),(54,134)],[(1,2),(0,134)]),
 '18.4':('left','up',[(54,4),(63,72),(72,134)],[(47,4),(16,72),(1,134)]),
 '19.1':('left','up',[(1,55),(10,93),(21,134)],[(0,55),(0,134)]),
}
UNAVAILABLE={'18.3':'The carriageway edge is outside the visible through lanes.',
             '18.5':'The narrow painted median margin gives no clear paved shoulder width.'}
MATCHED={'5.1':[(63,93,True),(0,30,False)],'5.5':[(86,105,True),(0,19,False)]}


def read(path):
    return json.loads(path.read_text())


def prepare():
    rows=[json.loads(s) for s in (SDP/'SDP-sama/temporal_groundtruth_v1/all_annotations.jsonl').read_text().splitlines()]
    selected=[r for r in rows if r['video_available'] and (r['video_id'].split('.')[0] in ('5','18') or r['video_id']=='19.1')]
    if set(r['video_id'] for r in selected)!=set(SETUPS)|set(UNAVAILABLE):
        raise ValueError('Project footage changed. Review camera coverage.')
    sources={}
    for r in selected:
        k=r['video_id']
        if k in SETUPS:
            side,direction,e,o=SETUPS[k]
            normalize=lambda points:[[x/240,y/135] for x,y in points]
            calibration=dict(side=side,direction=direction,edge=normalize(e),outer=normalize(o))
            check_calibration(calibration)
        else:calibration=None
        sources[k]=dict(video=r['video'],sha=r['source_video_sha256'],event=k.startswith('5.'),bounds=r['bounded_interval_seconds'],
                        calibration=calibration,reference_frames=r['frame_count'],reason=UNAVAILABLE.get(k))
    rules={name:digest(Path(__file__).with_name(name)) for name in ['shoulder_pass_geometry.py','shoulder_vehicle_tracks.py']}
    d=dict(sources=sources,matched={k:[list(r) for r in v] for k,v in MATCHED.items()},rules=rules,weights_sha='bf2d0c1efbc936eeee2bc95a48e80ebc86b891f61b0106485937fc29f9315fc0',
           design='All available SDP-05 sources, all available SDP-18 controls, and the known same-camera normal 19.1. Four previously reviewed within-camera intervals are evaluated separately. Ground-truth time bounds and offender boxes are used only in scoring. Whole-clip event credit requires motion evidence whose crossing frame lies in the supplied time range; actor match is reported separately. Controls with limited coverage are retained.')
    path=OUT/'design.json'
    if path.exists() and d!=read(path):raise ValueError('Pinned rules or evaluation population changed')
    if not path.exists():
        OUT.mkdir(exist_ok=True);save_json(path,d)
    return d


def actor_match(source,raw,events):
    import xml.etree.ElementTree as ET
    xml=SDP/'SDP-videos-boxing'/(Path(source['video']).stem+'.xml')
    if not xml.exists():return None
    root=ET.parse(xml)
    size=root.find('.//original_size')
    if size is None:return None
    sx=raw['size'][0]/float(size.findtext('width'));sy=raw['size'][1]/float(size.findtext('height'))
    by_frame={r['frame']:r['vehicles'] for r in raw['observations']}
    verified=[]
    for event in events:
        f=event['evidence']
        actor=next(v for v in by_frame[f] if v['track']==event['actor'])
        target=actor['box']
        vals=[]
        for track in root.findall('track'):
            if 'vehicle' not in track.get('label','').lower():continue
            b=track.find(f"box[@frame='{f}']")
            if b is None or b.get('outside')=='1':continue
            l,t,r,bot=[float(b.get(k))*scale for k,scale in zip(('xtl','ytl','xbr','ybr'),(sx,sy,sx,sy))]
            x,y,x2,y2=target
            inter=max(0,min(r,x2)-max(l,x))*max(0,min(bot,y2)-max(t,y))
            vals.append(inter/max(1,(x2-x)*(y2-y)+(r-l)*(bot-t)-inter))
        verified.append(dict(frame=f,actor=event['actor'],best_box_iou=round(max(vals,default=0),3),active_reference_boxes=len(vals)))
    return verified


def compare_sama(source,raw):
    """Compare automatic instances to box-prompted SAMA masks after predictions are frozen."""
    import xml.etree.ElementTree as ET
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    stem=Path(source['video']).stem
    root=ET.parse(SDP/'SDP-videos-boxing'/(stem+'.xml'))
    size=root.find('.//original_size')
    if size is None:return dict(annotated=0,matched=0,compared=0,iou_sum=0)
    w,h=raw['size'];sx=w/float(size.findtext('width'));sy=h/float(size.findtext('height'))
    frames={}
    for track in root.findall('track'):
        if 'vehicle' not in track.get('label','').lower():continue
        for b in track.findall('box'):
            if b.get('outside')=='1':continue
            box=[float(b.get(k))*scale for k,scale in zip(('xtl','ytl','xbr','ybr'),(sx,sy,sx,sy))]
            frames.setdefault(int(b.get('frame')),[]).append((track.get('id'),box))
    lo,hi=source['bounds']
    annotated=matched=0;scores=[]
    for row in raw['observations']:
        frame=row['frame'];targets=frames.get(frame,[]);objs=row['vehicles']
        if not lo<=frame/raw['fps']<=hi or not targets:continue
        annotated+=len(targets)
        if not objs:continue
        overlaps=np.zeros((len(targets),len(objs)))
        for i,(_,b) in enumerate(targets):
            for j,o in enumerate(objs):
                a=o['box']
                inter=max(0,min(b[2],a[2])-max(b[0],a[0]))*max(0,min(b[3],a[3])-max(b[1],a[1]))
                union=(b[2]-b[0])*(b[3]-b[1])+(a[2]-a[0])*(a[3]-a[1])-inter
                overlaps[i,j]=inter/max(1,union)
        # Maximize count above threshold first, then use IoU to resolve ties.
        for i,j in zip(*linear_sum_assignment(-((overlaps>=.3)*2+overlaps))):
            if overlaps[i,j]<.3:continue
            matched+=1
            png=SDP/'SDP-sama/full_masks_8b'/stem/('track_'+targets[i][0])/f'frame_{frame:06d}.png'
            if not png.is_file():continue
            with Image.open(png) as im:
                mask=np.asarray(im.convert('L').resize((w,h),Image.Resampling.NEAREST))>0
            if not mask.any():continue
            pred=np.zeros((h,w),dtype='uint8')
            cv2.fillPoly(pred,[np.array(objs[j]['outline'],dtype='int32')],1)
            scores.append(float(np.count_nonzero(mask&pred.astype(bool))/np.count_nonzero(mask|pred.astype(bool))))
    return dict(annotated=annotated,matched=matched,compared=len(scores),iou_sum=round(sum(scores),5))


def benchmark(d):
    results={}; matched={}; supplementary={}
    previous=read(SDP/'SDP-sama/shoulder_camera_pairs_8b_v2/design.json')
    extra={}
    for pair in previous['pairs']['train']:
        for key in pair:
            old=previous['cases'][key]
            if old['video_id'] in d['sources'] and d['sources'][old['video_id']]['sha']!=old['sha']:
                raise ValueError('Previously reviewed interval belongs to another source')
            extra.setdefault(old['video_id'],[]).append((old['first'],old['last'],old['event']))
    for key,c in d['sources'].items():
        if c['calibration'] is None:
            results[key]=dict(state='uncalibrated',reason=c['reason'])
            continue
        raw=read(OUT/'detections'/(key+'.json'))
        if raw['source_sha']!=c['sha'] or raw['extractor_sha'] not in (d['rules']['shoulder_vehicle_tracks.py'],COUNT_METADATA_EXTRACTOR) or raw['frames']!=c['reference_frames']:raise ValueError('Cached masks changed')
        result,observations,_=analyze(c['video'],c['calibration'],raw)
        if c['event']:
            result['sama_comparison']=compare_sama(c,raw)
            lo,hi=c['bounds']
            def in_time(e):return lo-1e-6<=e['evidence']/raw['fps']<=hi+1e-6
            result['timed_passes']=[e for e in result['passes'] if in_time(e)]
            # An overlap episode is visible throughout its run. Choose its first sampled frame in the reference interval for the box check.
            occ=[]
            for e in result['incursions']:
                frame=next((f for f in range(e['first'],e['last']+1,raw['stride']) if lo<=f/raw['fps']<=hi),None)
                if frame is not None:occ.append(dict(e,evidence=frame))
            result['timed_occupancy']=occ
            result['box_check']=actor_match(c,raw,result['timed_passes']) or []
            result['occupancy_box_check']=actor_match(c,raw,occ) or []
        for windows,output in [(d['matched'],matched),(extra,supplementary)]:
            if key not in windows:continue
            output[key]=[]
            for first,last,positive in windows[key]:
                window=[r for r in observations if first<=r['frame']<=last]
                value=summarize(window,c['calibration']['direction'],raw['fps'],raw['stride'])
                output[key].append(dict(first=first,last=last,event=positive,**value))
        keep=result['passes'] or result['incursions']
        evidence=keep[0]['evidence'] if keep else max(observations,key=lambda r:len(r['vehicles']))['frame']
        result['review_frame']=evidence
        event=keep[0] if keep else {}
        render_frame(key,c,raw,observations,event,evidence)
        if result['passes']:
            first=result['passes'][0]['first']
            result['before_frame']=first
            render_frame(key+'_before',c,raw,observations,event,first)
        results[key]=result
    return results,matched,supplementary


def render_frame(key,c,raw,rows,event,f):
    from shoulder_pass_evidence import overlay
    img=overlay(c['video'],raw,rows,c['calibration'],f,event)
    out=OUT/'evidence';out.mkdir(exist_ok=True)
    if not cv2.imwrite(str(out/(key+'.jpg')),img):raise ValueError('Evidence write failed')


def counts(d,results):
    pos=[r for k,r in results.items() if d['sources'][k]['event']]
    neg=[r for k,r in results.items() if not d['sources'][k]['event']]
    masks=[r['sama_comparison'] for r in pos]
    n=sum(b['compared'] for b in masks)
    return dict(mask_instances_annotated=sum(b['annotated'] for b in masks),mask_instances_matched=sum(b['matched'] for b in masks),
        mask_pairs=n,mean_sama_mask_iou=round(sum(b['iou_sum'] for b in masks)/n,3) if n else None,
        events=len(pos),ordinary=len(neg),timed_pass=sum(bool(r.get('timed_passes')) for r in pos),
        timed_incursion=sum(bool(r.get('timed_occupancy')) for r in pos),
        timed_actor=sum(any(i['best_box_iou']>=.3 for i in r.get('box_check',[])) for r in pos),
        occupancy_actor=sum(any(i['best_box_iou']>=.3 for i in r.get('occupancy_box_check',[])) for r in pos),
        event_insufficient=sum(r['state'] in ('uncalibrated','insufficient_evidence') for r in pos),
        false_pass=sum(r['state']=='pass_candidate' for r in neg),
        false_occupancy=sum(bool(r.get('incursions')) for r in neg),
        clear=sum(r['state']=='no_pass_observed' for r in neg),ordinary_insufficient=sum(r['state'] in ('uncalibrated','insufficient_evidence') for r in neg))


def table(cols,rows):
    head=''.join('<th>'+escape(s)+'</th>' for s in cols)
    body=''.join('<tr>'+''.join('<td>'+escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)
    return '<div class="scroll"><table><thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table></div>'


def report(d,results,matched,supplementary,stats):
    labels={'pass_candidate':'Possible pass','shoulder_occupancy':'Occupancy only','no_pass_observed':'No pass observed','insufficient_evidence':'Insufficient evidence','uncalibrated':'No usable calibration'}
    h=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Shoulder passing · SHAHEEN</title><style>body{max-width:1100px;margin:32px auto;padding:0 18px;color:#182a39;font:16px/1.5 system-ui}h2{margin-top:1.8em}th,td{padding:7px 10px;text-align:left;border-bottom:1px solid #cad5d8}table{border-collapse:collapse}th{background:#edf4f4}.scroll{overflow:auto}summary{cursor:pointer;font-weight:600;padding:7px 0}img{max-width:100%;height:auto}a{color:#126359}</style><body><a href="/model-evaluation/overview">SHAHEEN research evaluation</a><h1>Vehicle masks and shoulder passing</h1>',
       '<p>Vehicles were detected from the original video at approximately five samples per second. A reviewer draws the two shoulder boundaries on frame zero and selects traffic direction. Background features carry that calibration to later frames. The model follows all detected vehicles, and compares the lower-rear mask span with the shoulder. The detector receives no offender boxes, clip identifiers or supplied event times.</p>',
       '<p>A passing candidate requires sustained shoulder overlap and a nearby in-lane vehicle. Their image positions must reverse from behind to ahead while the shoulder vehicle advances with traffic. The other outcome, shoulder occupancy, records a vehicle extending at least 15% into the marked strip on three consecutive samples. Image positions provide a proxy for road distance.</p>',
       '<h2>Whole-video comparison</h2><p>All 15 available SDP-05 videos, five highway-normal videos and the previously matched ordinary clip 19.1 are included. Video 5.14 is missing. Event credit requires evidence in the supplied time interval. Vehicle identity is checked against an active source vehicle box with at least 0.30 intersection over union. Several source videos share a similar view or an incident. These results describe this collection.</p>']
    h.append(table(['Measure','Count'],[
       ['Shoulder occupancy within supplied time',f"{stats['timed_incursion']}/{stats['events']}"],
       ['Occupancy within time and overlapping an annotated vehicle',f"{stats['occupancy_actor']}/{stats['events']}"],
       ['Passing candidate within supplied time',f"{stats['timed_pass']}/{stats['events']}"],
       ['Passing candidate within time and overlapping an annotated vehicle',f"{stats['timed_actor']}/{stats['events']}"],
       ['Ordinary videos with a passing alert',f"{stats['false_pass']}/{stats['ordinary']}"],
       ['Ordinary videos with shoulder occupancy',f"{stats['false_occupancy']}/{stats['ordinary']}"],
       ['Ordinary videos with usable coverage and no pass or occupancy',f"{stats['clear']}/{stats['ordinary']}"],
       ['Ordinary videos without usable coverage',f"{stats['ordinary_insufficient']}/{stats['ordinary']}"]]))
    iou=stats['mean_sama_mask_iou']
    h.append(f"<h2>Comparison with SAMA-8B masks</h2><p>At the sampled event frames, the raw-video detector matched {stats['mask_instances_matched']}/{stats['mask_instances_annotated']} active annotated vehicle boxes at IoU ≥ 0.30. Across {stats['mask_pairs']} matched vehicle and frame pairs with a nonempty SAMA mask, mean mask IoU was {iou if iou is not None else 'unavailable'}. The comparison uses the automatic instance contour at detector resolution. The archived SAMA masks used source box prompts. This measures agreement on matched instances and includes repeated frames of the same vehicles.</p>")
    h.append('<h2>Earlier matched intervals</h2><p>Positive and ordinary intervals were rescored separately. The motion rule can use only frames inside each interval. Short intervals may show a car already on the shoulder before it moves ahead of another vehicle.</p>')
    h.append(table(['Clip','Source frames','Reference','System output','Aligned samples'],[
      [k,f"{r['first']}–{r['last']}",'Shoulder pass' if r['event'] else 'Ordinary',labels[r['state']],f"{r['aligned']}/{r['samples']}"]
       for k,pair in matched.items() for r in pair]))
    h.append('<details><summary>Six additional intervals used in the earlier SAMA adapter training study</summary><p>These pre-existing camera-paired windows were scored after defining the main comparison. They reuse footage above.</p>')
    h.append(table(['Clip','Source frames','Reference','System output','Aligned samples'],[
      [k,f"{r['first']}–{r['last']}",'Shoulder pass' if r['event'] else 'Ordinary',labels[r['state']],f"{r['aligned']}/{r['samples']}"]
       for k,pair in supplementary.items() for r in pair])+'</details>')
    h.append('<h2>Video evidence</h2><p>Yellow traces the shoulder-facing edge of the paint and blue traces the outside limit. Orange outlines identify the shoulder vehicle and cyan outlines identify the in-lane comparison. Each track number belongs to this detector.</p>')
    for key,r in results.items():
        c=d['sources'][key]
        h.append('<details><summary>'+escape(key+' · '+('Supplied shoulder pass' if c['event'] else 'Ordinary traffic')+' · '+labels[r['state']])+'</summary>')
        if not c['calibration']:h.append('<p>'+escape(c['reason'])+'</p></details>');continue
        if 'before_frame' in r:
            earlier=base64.b64encode((OUT/'evidence'/(key+'_before.jpg')).read_bytes()).decode()
            h.append(f'<p>Before the pass · frame {r["before_frame"]}</p><img width="640" alt="Before the candidate pass" src="data:image/jpeg;base64,{earlier}"><p>Passing evidence · frame {r["review_frame"]}</p>')
        thumb=base64.b64encode((OUT/'evidence'/(key+'.jpg')).read_bytes()).decode()
        text=f"Frame {r['review_frame']} at {r['review_frame']/r['fps']:.2f} s. Aligned {r['aligned']}/{r['samples']} samples. Vehicles measurable on {r['with_vehicles']} samples."
        h.append('<img width="640" alt="'+escape(text)+'" src="data:image/jpeg;base64,'+thumb+'"><p>'+escape(text)+'</p>')
        if c['event']:
            checks=r['box_check']; match=max((v['best_box_iou'] for v in checks),default=None)
            h.append(f"<p>Supplied event interval {c['bounds'][0]:.2f}–{c['bounds'][1]:.2f} s. Within it, {len(r['timed_occupancy'])} occupancy intervals and {len(r['timed_passes'])} candidate passes. Best passing-actor box IoU: {match if match is not None else 'unavailable'}.</p>")
        h.append(table(['Observation','Shoulder track','Other track','First frame','Last frame','Evidence frame'],
             [[kind,v['actor'],v.get('peer','—'),v['first'],v['last'],v['evidence']] for kind,items in [('Possible pass',r['passes']),('Occupancy',r['incursions'])] for v in items]))
        h.append('</details>')
    audit_path=OUT/'miss_review.json'
    if audit_path.exists():
        audit=read(audit_path)
        missed={k for k,c in results.items() if d['sources'][k]['event'] and not c.get('timed_occupancy')}
        if audit['design']==digest(OUT/'design.json') and set(audit['clips'])==missed:
            data=base64.b64encode((OUT/'evidence/missed_occupancy.jpg').read_bytes()).decode()
            h.append('<h2>Where the occupancy check missed the supplied event</h2><p>'+escape(audit['observation'])+'</p><img width="800" alt="Supplied vehicle boxes at three timestamps on each of the four missed videos" src="data:image/jpeg;base64,'+data+'">')
    h.append('<p>Open a video in SHAHEEN and select <b>Check shoulder passing</b> to analyze another camera. The result includes the calibration coverage and evidence frames. The raw-video instance segmentation model is <a href="https://docs.pytorch.org/vision/main/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn.html">Torchvision Mask R-CNN ResNet-50 FPN</a>.</p></body></html>')
    return '\n'.join(h)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=['prepare','detect','score']);stage=ap.parse_args().stage
    cv2.setNumThreads(1)
    d=prepare()
    if stage=='prepare':
        public={str(Path(c['video']).resolve()):dict(sha=c['sha'],calibration=c['calibration']) for c in d['sources'].values() if c['calibration']}
        save_json(OUT/'calibrations.json',public)
    if stage=='detect':
        from shoulder_vehicle_tracks import WEIGHT_NAME
        import torch
        weights=Path(torch.hub.get_dir())/'checkpoints'/WEIGHT_NAME
        if weights.is_file() and digest(weights)!=d['weights_sha']:
            raise ValueError('The cached vehicle model differs from the pinned COCO weights')
        cache_sources([(k,c['video'],c['sha']) for k,c in d['sources'].items() if c['calibration']],OUT/'detections')
    if stage=='score':
        results,matched,supplementary=benchmark(d);summary=counts(d,results)
        tmp=OUT/'report.tmp.html';tmp.write_text(report(d,results,matched,supplementary,summary),encoding='utf-8');tmp.replace(OUT/'report.html')
        save_json(OUT/'results.json',dict(completed=True,design=digest(OUT/'design.json'),counts=summary,sources=results,matched=matched,supplementary=supplementary))
        print(json.dumps(summary))


if __name__=='__main__':main()
