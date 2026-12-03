"""Score and publish road-edge answers with their visual evidence."""
import argparse
import base64
import hashlib
import io
from html import escape

import cv2
from PIL import Image, ImageDraw

from road_edge_localization import MOVING, OUT, QUESTIONS, STILL, marked_views, p, reference, ET
from test_sama_videos import save_json

VALUES = {'pass':['yes','no'], 'incursion':['extends','inside'], 'middle':['left','center','right'], 'shoulder':['left','right']}
LABEL = {'marked':'Full frame with target', 'zoom':'Target crop', 'mirror':'Mirrored target crop',
         'video':'Original video interval', 'camera_crop':'Camera crop of video interval',
         'pass':'Shoulder pass', 'incursion':'Extends onto shoulder', 'middle':'Lower-rear midpoint', 'shoulder':'Shoulder side'}


def answer_key(task, answer):
    return hashlib.sha256((QUESTIONS[task]+'\n'+answer).encode()).hexdigest()[:16]


def responses(d, partial=False):
    sig = p.digest(OUT/'design.json')
    for model, adapter in d['adapters'].items():
        path = OUT/(model+'_raw.json')
        if partial and not path.exists():
            continue
        raw = p.read(path)
        if raw['design'] != sig or raw['adapter'] != adapter['sha']:
            raise ValueError('Inputs differ from the prepared road-edge diagnostic')
        for case, c in d['cases'].items():
            for arm in MOVING+STILL:
                answers = raw['cases'].get(case,{}).get(arm)
                if partial and answers is None:
                    continue
                tasks = ['pass'] if arm in MOVING else ['middle','incursion','shoulder']
                if set(answers) != set(tasks):
                    raise ValueError('Incomplete group of model answers')
                for task in tasks:
                    ans = answers[task]
                    if ans['history'] or ans['question'] != QUESTIONS[task] or not ans['tokens']:
                        raise ValueError('Invalid standalone generation')
                    if arm == 'mirror' and ans['prompt_sha'] != raw['cases'][case]['zoom'][task]['prompt_sha']:
                        raise ValueError('Mirror has a different text prompt')
                    expected = c['expected'][task]
                    if arm == 'mirror':
                        expected = {'left':'right','right':'left'}.get(expected,expected)
                    yield dict(model=model, case=case, view=arm, task=task, text=ans['text'], expected=expected,
                               answer_key=answer_key(task,ans['text']))


def geometry_summary(d):
    rows = [row for c in d['cases'].values() if c['event'] for row in c['geometry'].values()]
    summary = {}
    for height in ('0.87','0.91','0.95'):
        values = [row['probes'][height] for row in rows]
        summary[height] = dict(frames=len(rows), both_extend=sum(v['mask']['incursion']==v['box']['incursion']=='extends' for v in values),
                               midpoint_agrees=sum(v['mask']['middle']==v['box']['middle'] for v in values))
    return summary


def score(d):
    rows = list(responses(d))
    grades = p.read(OUT/'grades.json')
    if set(grades) != {r['answer_key'] for r in rows}:
        raise ValueError('Missing or excess semantic answer grades')
    scores = {}
    mirror = {}
    for r in rows:
        task = r['task']
        predicted = grades[r['answer_key']]
        if predicted not in VALUES[task]+['unclear']:
            raise ValueError(f'Invalid grade for {r["answer_key"]}')
        r.update(predicted=predicted, correct=predicted==r['expected'])
        bucket = scores.setdefault(r['model'],{}).setdefault(r['view'],{}).setdefault(task,dict(correct=0,total=0,unclear=0))
        bucket['correct'] += r['correct']
        bucket['total'] += 1
        bucket['unclear'] += predicted=='unclear'
        if r['view'] in MOVING:
            bucket.setdefault('passes_found',0);bucket.setdefault('ordinary_cleared',0)
            bucket['passes_found'] += r['correct'] and predicted=='yes'
            bucket['ordinary_cleared'] += r['correct'] and predicted=='no'
    for model in d['adapters']:
        for task in ('middle','incursion','shoulder'):
            pairs = []
            for case in d['cases']:
                pair = [r for r in rows if r['case']==case and r['model']==model and r['task']==task and r['view'] in ('zoom','mirror')]
                pairs.append(all(r['correct'] for r in pair))
            mirror.setdefault(model,{})[task] = sum(pairs)
    return dict(completed=True, design=p.digest(OUT/'design.json'), scores=scores, mirror_pairs_correct=mirror,
                geometry=geometry_summary(d), answers=rows, evaluation=p.read(OUT/'evaluate.json'),
                grading='Codex assigned one meaning per distinct question and response, with case, adapter, and view hidden during assignment. Unresolved, nonresponsive and conflicting answers count as unclear and receive no credit.')


def image_tag(image, alt, width=360):
    image = image.copy()
    image.thumbnail((width,310))
    stream = io.BytesIO()
    image.convert('RGB').save(stream,'JPEG',quality=85)
    data = base64.b64encode(stream.getvalue()).decode()
    return f'<img alt="{escape(alt)}" src="data:image/jpeg;base64,{data}">'


def evidence(c):
    cap = cv2.VideoCapture(c['source'])
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES,c['anchor'])
        ok, bgr = cap.read()
        if not ok: raise ValueError('Unreadable anchor')
    finally:
        cap.release()
    frame = Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    marked = marked_views(frame,c['target_box'])
    annotated = frame.convert('RGBA')
    pts, _ = reference(ET.parse(c['xml']),c['anchor'])
    overlay = Image.new('RGBA',frame.size)
    mask = Image.open(c['masks']+'/frame_%06d.png'%c['anchor']).convert('L')
    if mask.getbbox():
        overlay.paste((58,225,144,115),(0,0,*frame.size),mask.point(lambda v:255 if v else 0))
    draw = ImageDraw.Draw(overlay)
    draw.line(pts+[pts[0]], fill='#ff58bf', width=4)
    if not c['event']:
        draw.rectangle(c['target_box'],outline='#00ffff',width=4)
    reference_view = Image.alpha_composite(annotated,overlay).crop(c['crop'])
    thumb = lambda im,alt: '<figure>'+image_tag(im,alt)+'<figcaption>'+escape(alt)+'</figcaption></figure>'
    return '<div class="gallery">'+''.join([thumb(marked['marked'],'Model input with cyan target corners'),
                          thumb(marked['zoom'],'Model input after target crop'),thumb(marked['mirror'],'Model input after horizontal flip'),
                          thumb(reference_view,'Reference overlay with stripe outline and '+('native mask' if c['event'] else 'manually selected box'))])+'</div>'


def table(cols, rows):
    head = ''.join('<th>'+escape(str(c))+'</th>' for c in cols)
    body = ''.join('<tr>'+''.join('<td>'+escape(str(v))+'</td>' for v in r)+'</tr>' for r in rows)
    return '<div class="scroll"><table><thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table></div>'


def report(d,r):
    count = lambda b:f"{b['correct']}/{b['total']}"
    h = ['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Road-edge localization | SHAHEEN</title>',
         '<style>body{max-width:1150px;margin:40px auto;padding:0 18px;color:#182a39;font:16px/1.5 system-ui}h2{margin-top:2em}table{border-collapse:collapse;width:100%;margin:12px 0}th,td{padding:7px 9px;border-bottom:1px solid #c9d7dd;text-align:left;vertical-align:top}th{background:#eef4f5}.scroll{overflow:auto}.gallery{display:flex;gap:12px;flex-wrap:wrap}figure{margin:0;width:min(250px,100%)}img{width:100%;height:auto}figcaption{font-size:.9em}summary{cursor:pointer;font-weight:600}details{padding:8px 0}a{color:#096271}</style>',
         '<body><a href="/model-evaluation/overview">SHAHEEN research evaluation</a><h1>Can SAMA locate a vehicle relative to a road-edge line?</h1>',
         '<p>Two frozen SAMA-8B adapters answered 88 questions about two shoulder passes and ordinary traffic recorded by the same two cameras. Each answer began a new conversation. These cameras were reserved from the camera-paired training experiment and have been inspected in prior evaluations.</p>',
         '<h2>Passing on the shoulder in unmarked video</h2><p>Each camera crop is fixed across the two intervals from that camera. The model sees moving frames and receives no vehicle marker. Counts use the explicit yes/no decision. The evidence section preserves the explanation, including cases where it identifies the wrong actor or action.</p>']
    h.append(table(['Adapter','Input','Passes identified','Ordinary intervals cleared','Unclear'],[
        [m,LABEL[v],f"{b['passes_found']}/2",f"{b['ordinary_cleared']}/2",b['unclear']]
        for m,views in r['scores'].items() for v in MOVING for b in [views[v]['pass']]]))
    h.append('<h2>Position of the marked vehicle in a still frame</h2><p>Each input contains five copies of the anchor frame. All four targets have the same cyan corner marks. In a horizontally flipped crop, the image direction reverses and the physical incursion stays the same.</p>')
    h.append(table(['Adapter','Input','Lower-rear midpoint','Any substantial shoulder overlap','Side of the road occupied by the shoulder'],[
        [m,LABEL[v]]+[count(views[v][q]) for q in ('middle','incursion','shoulder')]
        for m,views in r['scores'].items() for v in STILL]))
    h.append(table(['Adapter','Both crop orientations correct for midpoint','For shoulder overlap','For shoulder side'],
                   [[m]+[f"{tasks[t]}/4" for t in ('middle','incursion','shoulder')] for m,tasks in r['mirror_pairs_correct'].items()]))
    h.append('<h2>Native masks and the annotated stripe</h2><p>The road annotation follows the painted stripe. For each positive interval we measured where the lower part of the vehicle extended relative to the outer edge of that stripe. Each probe uses the indicated fraction of height in the box or mask. Overlap requires at least 15% of its horizontal span to extend onto the shoulder. A midpoint within the paint counts as centered. The boxes also prompted the original masks. This measures agreement between two image-space representations. Independent segmentation labels and ground-plane wheel positions are unavailable. Adjacent frames share the same vehicles.</p>')
    h.append(table(['Fraction of vehicle height','Box and mask both show shoulder extension','Box and mask agree on midpoint class'],
                   [[s,f"{g['both_extend']}/{g['frames']}",f"{g['midpoint_agrees']}/{g['frames']}"] for s,g in r['geometry'].items()]))
    h.append('<h2>Frames and model answers</h2><p>The green overlay shows the native mask and the pink outline follows the annotated paint. These overlays appear only in the reference images. Ordinary targets were selected by visual inspection. The original offender track has no mask at either ordinary anchor.</p>')
    for k,c in d['cases'].items():
        h.append(f'<h3>Clip {escape(c["video_id"])} · frames {c["first"]}–{c["last"]} · anchor {c["anchor"]}</h3>')
        h.append(evidence(c))
        h.append('<p>Reference for the displayed frame. Lower-rear midpoint '+escape(c['expected']['middle'])+', shoulder on image-'+c['side']+', target '+('extends onto the shoulder.' if c['event'] else 'inside the travel lane.')+'</p>')
        for model in d['adapters']:
            h.append('<details><summary>'+model.title()+' answers</summary>')
            h.append(table(['Input','Question','Expected','Scored response','Model wording'],[
                [LABEL[a['view']],LABEL[a['task']],a['expected'],a['predicted'],a['text']]
                for a in r['answers'] if a['case']==k and a['model']==model]))
            h.append('</details>')
    h.append('<h2>Questions given to the model</h2>'+table(['Task','Exact wording'],[(LABEL[t],q) for t,q in QUESTIONS.items()])+'<p>'+escape(r['grading'])+'</p></body></html>')
    return '\n'.join(h)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['texts','publish'])
    stage=ap.parse_args().stage
    d=p.read(OUT/'design.json')
    if stage=='texts':
        items={a['answer_key']:(a['task'],a['text']) for a in responses(d,partial=True)}
        for key,(task,answer) in sorted(items.items()):
            print(key,task,answer)
    else:
        cv2.setNumThreads(1)
        r=score(d)
        tmp=OUT/'report.tmp.html'
        tmp.write_text(report(d,r),encoding='utf-8')
        tmp.replace(OUT/'report.html')
        save_json(OUT/'results.json',r)
