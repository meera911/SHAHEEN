"""Recheck SHAHEEN's runtime motion and track continuity on all previously benchmarked sources."""
import json
from base64 import b64encode
from html import escape
from pathlib import Path

import cv2

import evaluate_shoulder_regions as multi
from shoulder_inspection import inspect, summarize_inspection
from shoulder_vehicle_tracks import digest
from test_sama_videos import save_json

OUT=multi.OUT.parent/'shoulder_pass_motion_v3'


def matched(result,basis):
    return any(event['motion_basis']==basis and check['best_box_iou']>=.30
               for event,check in zip(result.get('timed_passes',[]),result.get('box_check',[])))


def publish(result, previous, single):
    table=multi.baseline.table
    scores=result['counts']
    h=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Passing motion · SHAHEEN</title><style>body{font:16px/1.5 system-ui;color:#182a39;max-width:1080px;margin:36px auto;padding:0 18px}th,td{text-align:left;padding:6px 10px;border-bottom:1px solid #ccd7dd}table{border-collapse:collapse}.scroll{overflow:auto}figure{margin:.4em;display:inline-block;max-width:450px}img{max-width:100%}summary{cursor:pointer;margin:.5em 0}h2{margin-top:1.8em}</style><body><a href="/model-evaluation/overview">SHAHEEN research evaluation</a><h1>Passing motion and vehicle identity</h1>',
       '<p>SHAHEEN now distinguishes two observable sequences. In one, the shoulder vehicle moves from behind another vehicle to ahead of it. In the other, it starts alongside and moves fully ahead. The second rule requires two successive clearance observations, a consistent direction of travel, and relative movement after accounting for apparent vehicle size.</p>',
       '<p>All 15 available labeled shoulder-pass videos and six ordinary videos are included. Event credit requires a matching supplied time and actor box at IoU ≥ 0.30. These cameras were previously examined while developing the rules. Both earlier results are preserved.</p>']
    rows=[
        ['Shoulder occupancy with matching time and vehicle',single['occupancy_actor'],previous['occupancy_actor'],scores['occupancy_actor']],
        ['Behind-to-ahead with matching time and vehicle',single['timed_actor'],previous['timed_actor'],scores['behind_actor']],
        ['Either passing sequence with matching time and vehicle',single['timed_actor'],previous['timed_actor'],scores['timed_actor']],
        ['Ordinary videos flagged for a pass',single['false_pass'],previous['false_pass'],scores['false_pass']],
        ['Ordinary videos with insufficient shoulder coverage',single['ordinary_insufficient'],previous['ordinary_insufficient'],scores['ordinary_insufficient']]]
    h.append(table(['Measure','Single region','Multiple regions','Current runtime'],rows))
    h.append('<h2>Paired outcomes by video</h2>')
    h.append(table(['Clip','Reference','State','Matched behind-to-ahead','Matched alongside-to-clear','Track fragments joined'],
        [[k,'Shoulder pass' if k.startswith('5.') else 'Ordinary',s['state'].replace('_',' '),
          'Yes' if matched(s,'behind_to_ahead') else '—','Yes' if matched(s,'alongside_to_clear') else '—',len(s.get('track_links',[]))]
         for k,s in result['sources'].items()]))
    h.append('<h2>Additional motion evidence</h2>')
    for k,s in result['sources'].items():
        for reg in s['regions']:
            for event in reg['passes']:
                if event['motion_basis']!='alongside_to_clear':continue
                h.append(f"<h3>Clip {escape(k)} · {escape(reg['name'])}</h3><p>Track {event['actor']} moves ahead of track {event['peer']}. Frames {event['first']}–{event['last']}.</p>")
                for item in s.get('illustrations',[]):
                    if item['region']==reg['region'] and item['frame'] in (event['first'],event['evidence']):
                        data=b64encode((OUT/'evidence'/item['filename']).read_bytes()).decode()
                        h.append(f'<figure><img alt="Vehicle positions at frame {item["frame"]}" src="data:image/jpeg;base64,{data}"><figcaption>Frame {item["frame"]}</figcaption></figure>')
    h.append('<h2>Track continuity</h2>')
    h.append(table(['Clip','Earlier ID','Later ID','Frames','Adjacent box IoU'],[[k,e['previous'],e['following'],f"{e['last_frame']}–{e['first_frame']}",e['box_iou']] for k,s in result['sources'].items() for e in s.get('track_links',[])]))
    h.append('<h2>Same-camera intervals</h2>'+table(['Clip','Frames','Reference','Motion result'],[[k,f"{w['first']}–{w['last']}",'Pass' if w['event'] else 'Ordinary',w['state'].replace('_',' ')] for k,items in result['windows'].items() for w in items]))
    h.append('<p><a href="/model-evaluation/shoulder-pass-regions/report.html">Inspect road region boundaries and earlier per-region evidence</a></p></body></html>')
    path=OUT/'report.tmp.html';path.write_text('\n'.join(h));path.replace(OUT/'report.html')


def main():
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    layout=multi.read(multi.OUT/'design.json')
    if layout!=multi.prepare():raise ValueError('Prior videos, vehicle tracks or calibrations changed')
    spec=dict(geometry=layout['geometry'],calibrations=multi.digest(multi.OUT/'design.json'),previous=multi.digest(multi.OUT/'results.json'),
              rules={f:digest(Path(__file__).with_name(f)) for f in ('shoulder_inspection.py','shoulder_track_continuity.py','shoulder_pass_motion.py')},
              population=list(layout['cases']),scoring='Earlier project clips, exploratory same-source comparison. Report longstanding behind-to-ahead and new alongside-to-clear criteria separately. All candidates must match the reference time and a target vehicle box.')
    target=OUT/'design.json'
    if target.exists() and multi.read(target)!=spec:raise ValueError('Motion comparison inputs changed')
    if not target.exists():save_json(target,spec)
    result=multi.evaluate(layout,inspect_video=inspect,summarize_window=summarize_inspection,output=OUT)
    result['design']=digest(target)
    for basis,key in [('behind_to_ahead','behind_actor'),('alongside_to_clear','completion_actor')]:
        result['counts'][key]=sum(matched(r,basis) for r in result['sources'].values())
    old=multi.read(multi.OUT/'results.json')['counts']
    publish(result,old,result['previous'])
    save_json(OUT/'results.json',result)
    print(json.dumps(result['counts']))


if __name__=='__main__':main()
