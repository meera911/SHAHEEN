"""Paired multi-region evaluation with the previous shoulder detector and identical vehicle tracks."""
import argparse
import base64
from html import escape
from pathlib import Path

import cv2

import evaluate_shoulder_geometry as baseline
from shoulder_regions import analyze_regions, region_list, summarize_regions
from shoulder_pass_evidence import overlay
from shoulder_vehicle_tracks import digest, cache_sources
from test_sama_videos import save_json

OUT = baseline.OUT.parent/'shoulder_pass_multiregion_v2'
read = baseline.read


def strip(name, edge, outer, limit=(), *, kind='shoulder', direction='up', side='right'):
    norm = lambda points:[[x/640,y/360] for x,y in points]
    return dict(name=name,kind=kind,edge=norm(edge),outer=norm(outer),lane_limit=norm(limit),direction=direction,side=side)


# Traced on frame zero. Exit lanes and unpaved medians are outside the marked strips.
SECOND = {
    '5.1':[strip('Right shoulder',[(337,30),(457,81),(628,153)],[(380,30),(520,81),(639,121)])],
    '5.3':[strip('Right shoulder',[(409,130),(486,245),(561,359)],[(557,130),(638,203),(639,359)])],
    '5.4':[strip('Right shoulder',[(450,125),(530,158),(635,200)],[(536,125),(632,158),(639,200)])],
    '5.5':[strip('Left shoulder',[(4,209),(24,275),(47,359)],[(0,209),(0,359)],side='left')],
    '5.6':[strip('Right shoulder',[(265,18),(400,148),(620,347)],[(365,18),(548,148),(639,217),(639,347)])],
    '5.9':[strip('Right shoulder',[(414,123),(478,153),(525,175)],[(509,123),(637,158),(639,175)])],
    '5.10':[strip('Painted divider',[(266,81),(171,149),(36,240),(1,264),(0,350)],[(296,81),(225,149),(125,245),(24,350)],kind='island',direction='down')],
    '5.11':[
        strip('Exit shoulder',[(501,41),(482,67),(473,95),(476,117),(493,143),(526,174),(632,233)],
              [(538,41),(526,67),(523,95),(527,117),(557,143),(622,174),(639,194),(639,233)],
              [(422,41),(408,67),(398,95),(395,117),(402,143),(422,174),(497,233)]),
        strip('Exit chevrons',[(342,118),(364,153),(412,181)],[(393,118),(400,153),(423,181)],kind='island')],
    '5.12':[
        strip('Exit shoulder',[(478,78),(488,102),(505,134),(529,167),(556,189)],
              [(517,78),(535,102),(558,128),(559,189)],
              [(435,78),(429,102),(435,134),(449,167),(469,189)]),
        strip('Exit chevrons',[(282,80),(321,111),(356,137)],[(375,80),(366,111),(360,137)],kind='island')],
    '5.13':[
        strip('Exit shoulder',[(445,17),(436,29),(441,40),(464,55),(502,73),(628,119)],
              [(461,17),(473,29),(489,40),(534,55),(576,73),(639,99),(639,119)],
              [(404,17),(401,29),(399,40),(406,55),(431,73),(512,119)]),
        strip('Exit chevrons',[(326,48),(366,69),(424,97),(473,121)],[(375,48),(392,69),(434,97),(484,121)],kind='island')],
    '18.2':[strip('Right shoulder',[(280,21),(418,92),(622,198)],[(342,21),(525,92),(639,140),(639,198)])],
    '18.3':[strip('Exit chevrons',[(468,94),(509,117),(556,141)],[(508,94),(523,117),(563,141)],kind='island')],
    '18.4':[strip('Right shoulder',[(298,19),(426,60),(630,126)],[(369,19),(522,60),(639,91),(639,126)])],
    '19.1':[strip('Right shoulder',[(276,64),(322,103),(365,139)],[(394,64),(454,103),(513,139)])]
}


def rawfile(key):
    previous=baseline.OUT/'detections'/(key+'.json')
    return previous if previous.is_file() else OUT/'detections'/(key+'.json')


def prepare():
    prior=read(baseline.OUT/'design.json')
    cases={}
    for key,c in prior['sources'].items():
        original=c['calibration']
        regions=([dict(original,name='Original shoulder',kind='shoulder')] if original else [])+SECOND.get(key,[])
        regions=region_list(dict(regions=regions)) if regions else []
        cases[key]=dict(video=c['video'],sha=c['sha'],regions=regions,
                        tracks_sha=digest(rawfile(key)) if regions else None)
    d=dict(previous_design=digest(baseline.OUT/'design.json'),previous_results=digest(baseline.OUT/'results.json'),
           geometry=digest(Path(__file__).with_name('shoulder_pass_geometry.py')),regions_rule=digest(Path(__file__).with_name('shoulder_regions.py')),
           cases=cases,scoring='Reuse previous masks, timing, box IoU threshold and 21 sources. Assess shoulders and painted islands separately. Region selection follows an earlier review of missed events; this is a development comparison.')
    return d


def timed(c,raw,result):
    lo,hi=c['bounds']
    passes=[e for e in result['passes'] if lo<=e['evidence']/raw['fps']<=hi]
    def in_window(items):
        chosen=[]
        for e in items:
            f=next((f for f in range(e['first'],e['last']+1,raw['stride']) if lo<=f/raw['fps']<=hi),None)
            if f is not None:chosen.append(dict(e,evidence=f))
        return chosen
    occ=in_window(result['incursions']);islands=in_window(result['islands'])
    return dict(timed_passes=passes,timed_occupancy=occ,box_check=baseline.actor_match(c,raw,passes) or [],
                occupancy_box_check=baseline.actor_match(c,raw,occ) or [],island_box_check=baseline.actor_match(c,raw,islands) or [])


def evaluate(d, *, inspect_video=None, summarize_window=summarize_regions, output=OUT):
    original=read(baseline.OUT/'design.json');old=read(baseline.OUT/'results.json')
    results={}; windows={}; evidence=output/'evidence';evidence.mkdir(exist_ok=True)
    for key,c in original['sources'].items():
        config=d['cases'][key];before=old['sources'][key]
        if not config['regions']:
            results[key]=dict(state='uncalibrated',reason=c['reason'],regions=[],passes=[],incursions=[],islands=[])
            continue
        raw=read(rawfile(key))
        if raw['source_sha']!=config['sha'] or raw['frames']!=c['reference_frames'] or raw['extractor_sha'] not in (original['rules']['shoulder_vehicle_tracks.py'],baseline.COUNT_METADATA_EXTRACTOR):
            raise ValueError('Tracks or footage changed for '+key)
        if inspect_video is None:
            result,panels,regions=analyze_regions(c['video'],config,raw)
        else:
            result,panels,regions,raw=inspect_video(c['video'],config,raw)
        if c['event']:
            result.update(timed(c,raw,result),sama_comparison=before['sama_comparison'])
        # Evaluate each of the previously saved paired intervals with the identical samples.
        for group in ('matched','supplementary'):
            for w in old[group].get(key,[]):
                first,last=w['first'],w['last']
                subset=[[r for r in rows if first<=r['frame']<=last] for rows in panels]
                sw=summarize_window(regions,subset,raw['fps'],raw['stride'])
                windows.setdefault(key,[]).append(dict(first=first,last=last,event=w['event'],group=group,previous=w['state'],state=sw['state']))
        illustrations=[]
        for i,(r,region) in enumerate(zip(result['regions'],regions)):
            rows=panels[i]
            # Show the actual actor for each area's first pass or occupancy, otherwise a calibration sample.
            event=next(iter(r['passes'] or r['incursions']),{})
            f=event.get('evidence',0)
            for frame in sorted({event.get('first',f),f}):
                image=overlay(c['video'],raw,rows,region,frame,event)
                filename=f'{key}_{i}_{frame}.jpg'
                if not cv2.imwrite(str(evidence/filename),image):raise ValueError('Failed to save evidence')
                illustrations.append(dict(region=i,frame=frame,filename=filename))
        result['illustrations']=illustrations
        results[key]=result
    stats=baseline.counts(original,results)
    stats['false_pass']=sum(bool(result['passes']) for key,result in results.items() if not original['sources'][key]['event'])
    return dict(completed=True,design=digest(OUT/'design.json'),sources=results,counts=stats,previous=old['counts'],windows=windows)


def publish(d,r):
    old=read(baseline.OUT/'results.json');ground=read(baseline.OUT/'design.json')['sources']
    t=baseline.table
    h=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Multiple road regions · SHAHEEN</title><style>body{max-width:1050px;margin:36px auto;padding:0 18px;color:#182a39;font:16px/1.5 system-ui}table{border-collapse:collapse}th,td{padding:6px 10px;border-bottom:1px solid #cad5d8;text-align:left}.scroll{overflow:auto}summary{cursor:pointer;font-weight:600;padding:8px 0}figure{display:inline-block;max-width:460px;margin:8px}img{width:100%}h2{margin-top:1.8em}</style><body><a href="/model-evaluation/overview">SHAHEEN research evaluation</a><h1>Shoulder passing across multiple road regions</h1>',
       '<p>We traced visible shoulders and painted exit islands on frame zero after reviewing earlier misses. Both versions use the same vehicle-mask and motion rules. A passing candidate requires a shoulder vehicle to move ahead of a nearby in-lane vehicle. Exit shoulders have a marked comparison-lane limit. Painted islands have their own occupancy result.</p>',
       '<p>All 15 available shoulder-pass and six ordinary videos from the earlier comparison are included. Event credit requires a matching time and overlap with an annotated vehicle box at IoU ≥ 0.30. This comparison measures performance on previously inspected footage.</p>']
    h.append(t(['Measure','One region','Multiple regions'],[[title,f"{r['previous'][key]}/{r['previous'][den]}",f"{r['counts'][key]}/{r['counts'][den]}"] for title,key,den in [
        ('Shoulder occupancy with matching time and vehicle','occupancy_actor','events'),('Passing with matching time and vehicle','timed_actor','events'),
        ('Ordinary clips with a passing alert','false_pass','ordinary'),('Ordinary clips with a shoulder occupancy alert','false_occupancy','ordinary'),('Ordinary clips with insufficient shoulder coverage','ordinary_insufficient','ordinary')]]))
    h.append('<p>A clip calibrated only for a painted island has insufficient shoulder coverage. A track on a painted island does not count toward shoulder recall. Each unit in the table is one source video.</p>')
    def actor(s,field):
        return any(v['best_box_iou']>=.30 for v in s.get(field,[]))
    h.append('<h2>Source comparison</h2>'+t(['Video','Supplied label','Original shoulder result','Multiple-region shoulder result','Timed, actor-matched pass','Painted island occupied'],[
        [k,'Shoulder pass' if ground[k]['event'] else 'Ordinary',old['sources'][k]['state'].replace('_',' '),s['state'].replace('_',' '),
         ('Yes' if actor(s,'box_check') else 'No') if ground[k]['event'] else '—',
         'Yes' if s['islands'] else 'No' if any(x['kind']=='island' for x in s['regions']) else '—'] for k,s in r['sources'].items()]))
    h.append('<h2>Previously reviewed intervals</h2>'+t(['Clip','Frames','Reference','Original','Multiple regions'],[
        [k,f"{w['first']}–{w['last']}",'Pass' if w['event'] else 'Ordinary',w['previous'].replace('_',' '),w['state'].replace('_',' ')] for k,items in r['windows'].items() for w in items]))
    h.append('<h2>Per-region evidence</h2><p>Yellow marks the lane-side boundary, blue the far boundary and violet the optional traffic-lane limit. The shoulder vehicle is outlined in orange and its in-lane comparison in cyan.</p>')
    for k,s in r['sources'].items():
        h.append(f'<details><summary>{escape(k)} · {len(s["regions"])} regions</summary>')
        if not s['regions']:h.append('<p>'+escape(s['reason'])+'</p>')
        for i,rr in enumerate(s['regions']):
            h.append('<h3>'+escape(rr['name'])+'</h3><p>'+escape(rr['state'].replace('_',' '))+f" · {rr['aligned']}/{rr['samples']} aligned samples</p>")
            for im in s['illustrations']:
                if im['region']!=i:continue
                encoded=base64.b64encode((OUT/'evidence'/im['filename']).read_bytes()).decode()
                h.append(f'<figure><img alt="Tracked vehicles at frame {im["frame"]}" src="data:image/jpeg;base64,{encoded}"><figcaption>Frame {im["frame"]} · {im["frame"]/s["fps"]:.2f} s</figcaption></figure>')
        h.append('</details>')
    h.append('</body></html>')
    tmp=OUT/'report.tmp.html';tmp.write_text('\n'.join(h));tmp.replace(OUT/'report.html')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=['prepare','score']);stage=ap.parse_args().stage
    cv2.setNumThreads(1);OUT.mkdir(exist_ok=True)
    if stage=='prepare' and not rawfile('18.3').exists():
        c=read(baseline.OUT/'design.json')['sources']['18.3']
        cache_sources([('18.3',c['video'],c['sha'])],OUT/'detections')
    d=prepare();path=OUT/'design.json'
    if stage=='prepare' and not path.exists():save_json(path,d)
    if d!=read(path):raise ValueError('Pinned multi-region comparison changed')
    if stage=='prepare':
        save_json(OUT/'calibrations.json',{str(Path(c['video']).resolve()):dict(sha=c['sha'],calibration=dict(regions=c['regions'])) for c in d['cases'].values() if c['regions']})
    else:
        r=evaluate(d);publish(d,r);save_json(OUT/'results.json',r);print(r['counts'])
