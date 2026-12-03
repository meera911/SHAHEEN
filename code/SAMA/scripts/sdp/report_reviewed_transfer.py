"""Render ground-truth comparisons and evidence thumbnails for the frozen transfer study."""
import argparse
from html import escape
from pathlib import Path

from evaluate_reviewed_transfer import OUT, TEMPORAL, pilot
from test_sama_videos import save_json

MODELS = ('v6', 'six', 'repair')
NAMES = dict(v6='V6', six='Six-video adapter', repair='History repair')


def make_sheets(design):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw
    from run_sama import read_frames
    cv2.setNumThreads(1)
    refs = {r['video_id']:r for s in ['development','validation','test'] for r in pilot.rows(TEMPORAL/(s+'.jsonl'))}
    folder = OUT/'frames'
    folder.mkdir(exist_ok=True)
    for case in design['cases']:
        vid = case['video_id']
        ref = refs[vid]
        bounds = (0, case['frames']-1)
        if case['event']:
            bounds = (max(0,ref['start_frame_derived']-2), min(bounds[1],ref['end_frame_inclusive_derived']+2))
        start, end = bounds
        indices = sorted({round(n) for n in np.linspace(start,end,6)})
        frames = read_frames(case['source'],indices)
        sheet = Image.new('RGB',(960,206*2),'#182027')
        dr = ImageDraw.Draw(sheet)
        for j,(idx,im) in enumerate(zip(indices,frames)):
            im.thumbnail((320,180))
            x = (j%3)*320
            y = (j//3)*206
            sheet.paste(im,(x+(320-im.width)//2,y+(180-im.height)//2))
            dr.text((x+5,y+184),f'{vid}   {idx/ref["fps"]:.2f} s   frame {idx}',fill='white')
        sheet.save(folder/(vid+'.jpg'),quality=86)


def tally(items):
    return dict(n=len(items),id=sum(x['id_ok'] for x in items),direct=sum(x['direct_ok'] for x in items),
                dialogue=sum(x['dialogue_ok'] for x in items),normal=sum(not x['event'] for x in items),
                direct_accusations=sum(x['direct_accusation'] for x in items), dialogue_accusations=sum(x['dialogue_accusation'] for x in items))


def table(headers, rows):
    cells = ''.join('<th>'+escape(str(h))+'</th>' for h in headers)
    body = ''.join('<tr>'+''.join('<td>'+escape(str(c))+'</td>' for c in row)+'</tr>' for row in rows)
    return '<table><thead><tr>'+cells+'</tr></thead><tbody>'+body+'</tbody></table>'


def report(d):
    r = pilot.read(OUT/'semantic_review.json')
    sha = pilot.digest(OUT/'design.json')
    raw = {m:pilot.read(OUT/(m+'_raw.json')) for m in MODELS}
    ab = pilot.read(OUT/'ablation.json')
    if (pilot.read(OUT/'evaluate.json')['design'] != sha or ab['design'] != sha
        or r['raw_hashes'] != {name:pilot.digest(OUT/name) for name in ['ablation.json',*(m+'_raw.json' for m in MODELS)]}):
        raise ValueError('Reviewed predictions differ from the scored files')
    reviewed = [row for row in pilot.rows(pilot.REVIEW) if row['video_id'] in pilot.IDS]
    reference_types = {row['reviewed_conversation'][5]['content'] for row in reviewed}
    scores = {}
    wording = {}
    for model, run in raw.items():
        if run['design']!=sha or run['adapter']!=d['adapters'][model]['sha']:
            raise ValueError('Adapter identity mismatch')
        grades = r['grades'][model]
        if set(grades)!=set(run['cases']) or set(grades)!={x['video_id'] for x in d['cases']}:
            raise ValueError('Incomplete grades '+model)
        scored = []
        for case in d['cases']:
            vid = case['video_id']
            g = grades[vid]
            item = run['cases'][vid]
            turns = item['turns']
            history = []
            for answer in turns:
                if answer['history'] != history:
                    raise ValueError('Broken dialogue '+vid)
                history.extend([dict(role='user',content=answer['question']),dict(role='assistant',content=answer['text'])])
            if item['direct']['history'] or item['category']['history'] or turns[-1]['question']!=item['direct']['question']:
                raise ValueError('Invalid controls '+vid)
            for arm in ['direct','dialogue']:
                if g[arm] not in ('correct','partial','wrong','accusation','unclear') or (case['event'] and g[arm]=='accusation'):
                    raise ValueError('Invalid semantic grade '+vid)
            scored.append(dict(video_id=vid,event=case['event'],category=case['category'],split=case['split'],
                            id_ok=item['category']['text']==case['category'],direct_ok=g['direct']=='correct',
                            dialogue_ok=g['dialogue']=='correct',direct_accusation=g['direct']=='accusation',
                            dialogue_accusation=g['dialogue']=='accusation'))
        scores[model] = {k:tally([x for x in scored if f(x)]) for k,f in {
            'overall':lambda x:True, 'pilot_categories':lambda x:x['category']!='SDP-19',
            'residential':lambda x:x['category']=='SDP-19', 'events':lambda x:x['event'],
            'ordinary':lambda x:not x['event'],'test':lambda x:x['split']=='test'}.items()}
        wording[model] = {}
        for arm in ['direct','dialogue']:
            matches = []
            for vid,item in run['cases'].items():
                prediction = item['direct'] if arm=='direct' else item['turns'][2]
                if prediction['text'] in reference_types:
                    matches.append(dict(video_id=vid,grade=grades[vid][arm],text=prediction['text']))
            wording[model][arm] = matches
    body = ['<h1>SAMA-8B transfer to eleven other videos</h1>', '<p>'+escape(r['finding'])+'</p>',
            '<h2>Comparison with supplied ground truth</h2>']
    for group,title in [('overall','All clips'),('events','Violations'),('ordinary','Normal driving'),
                        ('pilot_categories','Categories represented in six-video training'),('residential','Residential driving, additional category'),('test','Test split only')]:
        grid = []
        for m in MODELS:
            s=scores[m][group]
            frac=lambda key:f"{s[key]}/{s['n']}"
            fp=lambda key:f"{s[key]}/{s['normal']}" if s['normal'] else '—'
            grid.append([NAMES[m],frac('id'),frac('direct'),frac('dialogue'),fp('direct_accusations'),fp('dialogue_accusations')])
        body += ['<h3>'+title+'</h3>', table(['Adapter','Exact ID','Direct type','Dialogue type','False accusations, direct','False accusations, dialogue'],grid)]
    body += ['<h2>Repeated answer wording</h2><p>Number of clips whose complete type answer exactly matches a type answer from the six reviewed training videos. A short category name can legitimately be identical across clips. An incorrect match measures where reused wording was applied to a different action.</p>',
             table(['Adapter','Direct exact matches','Direct incorrect matches','Dialogue exact matches','Dialogue incorrect matches'],
                   [[NAMES[m],len(wording[m]['direct']),sum(x['grade']!='correct' for x in wording[m]['direct']),
                     len(wording[m]['dialogue']),sum(x['grade']!='correct' for x in wording[m]['dialogue'])] for m in MODELS])]
    body += ['<h2>Method</h2>'] + ['<p>'+escape(d[k])+'</p>' for k in ['population','sampling','dialogue','scoring']]
    body += ['<p>'+escape(r['grading_method'])+'</p>']
    body += ['<p>'+escape(r['limitations'])+'</p>','<h2>Turn-signal carryover on clip 12.1</h2>',
             '<p>'+escape(d['ablation'])+'</p>','<p>'+escape(r['ablation_finding'])+'</p>',
             table(['History','Verbatim model answer'],[(k,v['text']) for k,v in ab['answers'].items()])]
    body += ['<h2>Evidence by video</h2><p>Thumbnails use the annotated event interval for violations and the whole clip for normal driving. All model inputs used the whole clip.</p>']
    for c in d['cases']:
        vid = c['video_id']
        body += [f'<details><summary>Video {vid} · {c["category"]} · {c["split"]}</summary>',
                 '<p>'+escape(c['reference'])+'</p>',f'<p><a href="{Path(c["source"]).as_uri()}">Open source video</a></p>',
                 f'<img width="900" loading="lazy" src="frames/{vid}.jpg" alt="Six evidence frames from video {vid}">']
        for m in MODELS:
            g = r['grades'][m][vid]
            case = raw[m]['cases'][vid]
            body += ['<h3>'+NAMES[m]+'</h3>',table(['Output','Verbatim prediction','Grade'],
                     [('ID',case['category']['text'],'correct' if case['category']['text']==c['category'] else 'wrong'),
                      ('Direct type',case['direct']['text'],g['direct']),('Scene',case['turns'][0]['text'],'—'),
                      ('Actor',case['turns'][1]['text'],'—'),('Dialogue type',case['turns'][2]['text'],g['dialogue'])])]
        body += ['</details>']
    examples = pilot.read(OUT/'training_examples.json')
    body += ['<h2>Training examples for the next shoulder-use experiment</h2>',
             '<p>'+escape(examples['scope'])+'</p>',
             '<p>Use the paired intervals from clip 5.9 to test whether an answer tracks a vehicle crossing the edge line in the same camera view. Additional ordinary highway recordings are needed to test transfer to new sites.</p>']
    for x in examples['examples']:
        body += ['<details><summary>Training video '+escape(x['video_id'])+' · frames '+str(x['start_frame'])+'–'+str(x['end_frame_inclusive'])+'</summary>',
                 '<p>'+escape(x['question'])+' '+escape(x['answer'])+'</p>',
                 '<img width="900" loading="lazy" alt="Three frames of the marked shoulder" src="'+escape(x['evidence'])+'"></details>']
    body += ['<p>'+ ' · '.join(f'<a href="{f}">{l}</a>' for f,l in [
        ('design.json','Test design'),('results.json','Counts'),('semantic_review.json','Answer grades'),('ablation.json','History controls'),('training_examples.json','Training examples'),
        *((m+'_raw.json', NAMES[m]+' generations') for m in MODELS)])+'</p>']
    save_json(OUT/'results.json',dict(design=sha,scores=scores,wording_matches=wording,finding=r['finding'],ablation_finding=r['ablation_finding'],
                                  review_sha256=pilot.digest(OUT/'semantic_review.json'), limitations=r['limitations']))
    (OUT/'report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SAMA-8B transfer evaluation</title><style>body{font:16px/1.45 system-ui;color:#202d38;max-width:1100px;margin:2em auto;padding:0 1em}h1,h2,h3{line-height:1.25}table{border-collapse:collapse;width:100%;margin:.6em 0 1.4em}td,th{padding:.5em;border:1px solid #bdc9cf;text-align:left}th{background:#e6f0f3}summary{cursor:pointer;font-weight:bold;padding:.6em}details{margin:1em 0;border-top:1px solid #aab4b8}img{max-width:100%;height:auto}a{color:#165778}</style><main>'+''.join(body)+'</main></html>')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['frames','report'])
    args = parser.parse_args()
    (make_sheets if args.stage=='frames' else report)(pilot.read(OUT/'design.json'))
