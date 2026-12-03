"""Score category meaning, normal accusations and paired discrimination on fixed cameras."""
import argparse
import base64
from html import escape
from pathlib import Path

from camera_paired_shoulders import OUT, TYPE, SCENE, ACTOR, first, p, pair
from report_shoulder_pilot import table,text_key
from test_sama_videos import save_json

MODELS=('parent','candidate')


def frames(d):
    import cv2
    import xml.etree.ElementTree as ET
    from PIL import Image,ImageDraw
    from run_sama import read_frames
    cv2.setNumThreads(1);folder=OUT/'frames';folder.mkdir(exist_ok=True)
    for k,c in d['cases'].items():
        idx=[c['first']+round(i*(c['frames']-1)/3) for i in range(4)]
        sheet=Image.new('RGB',(4*232,152),'#14212a');draw=ImageDraw.Draw(sheet)
        for j,(i,im) in enumerate(zip(idx,read_frames(c['source'],idx))):
            im.thumbnail((230,129));sheet.paste(im,(j*232,0));draw.text((j*232+3,131),f'{c["video_id"]} · frame {i}',fill='white')
        sheet.save(folder/(k+'.jpg'),quality=84)
    counts={}
    for group in d['pairs']['reserved']:
        for k in group:
            c=d['cases'][k]
            xml=p.SDP/'SDP-videos-boxing'/(Path(c['source']).stem+'.xml')
            tracks=ET.parse(xml).findall('track')
            marked={int(b.get('frame')) for t in tracks if t.get('label')=='vehicle'
                    for b in t.findall('box') if b.get('outside')=='0'}
            count=sum(i in marked for i in range(c['first'],c['last']+1))
            counts[k]=dict(frames=c['frames'],frames_with_annotated_vehicle=count,xml_sha256=p.digest(xml))
    save_json(OUT/'box_review.json',counts)


def texts(raw):
    for key,entry in raw['cases'].items():
        for text in (entry['direct']['text'],entry['turns'][2]['text']):yield key,text
    for key,entry in raw['swaps'].items():yield key,entry['reply']['text']


def blind_keys():
    found={}
    for model in MODELS:
        path=OUT/(model+'_raw.json')
        if path.exists():
            for clip,text in texts(p.read(path)):
                key=text_key(clip,text)
                if key in found and found[key]!=(clip,text):raise ValueError('Grading key collision')
                found[key]=(clip,text)
    return found


def reviewed_grades():
    """Reuse earlier text judgments on the same whole source, never across windows."""
    result=p.read(first.OUT/'grades.json')
    manual=OUT/'manual_grades.json'
    if manual.exists():
        for k,grade in p.read(manual).items():
            if k in result and result[k]!=grade:raise ValueError('Existing answer regraded')
            result[k]=grade
    return result


def panel(cases,raw,grades):
    counts=dict(n=len(cases),shoulders=0,ordinary=0,exact_ids=0,catalog_ids=0,direct_correct=0,dialogue_correct=0,
                direct_shoulder=0,dialogue_shoulder=0,direct_accusations=0,dialogue_accusations=0)
    for c in cases:
        key=c['key'];entry=raw['cases'][key]
        shoulder=c['event'] if 'cam' in c else c['category']=='SDP-05'
        counts['shoulders']+=int(shoulder);counts['ordinary']+=int(not c['event'])
        h=[]
        if entry['direct']['history'] or entry['direct']['question']!=TYPE:raise ValueError('Direct question mismatch')
        if len(entry['turns'])!=3:raise ValueError('Incomplete dialogue')
        for q,a in zip([SCENE,ACTOR,TYPE],entry['turns']):
            if q!=a['question'] or h!=a['history']:raise ValueError('Invalid generated history')
            h+=pair(q,a['text'])
        if 'cam' not in c:
            counts['catalog_ids']+=1;counts['exact_ids']+=int(entry['category']['text']==c['category'])
        for arm,text in [('direct',entry['direct']['text']),('dialogue',entry['turns'][2]['text'])]:
            grade=grades[text_key(key,text)]
            if grade=='accusation' and c['event']:raise ValueError('False-accusation grade on an annotated event')
            counts[arm+'_correct']+=int(grade=='correct')
            counts[arm+'_shoulder']+=int(shoulder and grade=='correct')
            counts[arm+'_accusations']+=int(not c['event'] and grade=='accusation')
    return counts


def score(d):
    sig=p.digest(OUT/'design.json');grades=p.read(OUT/'grades.json')
    if p.read(OUT/'evaluate.json')['design']!=sig or set(grades)!=set(blind_keys()):raise ValueError('Incomplete grading')
    if not set(grades.values())<={'correct','accusation','wrong','partial','unclear'}:raise ValueError('Unknown grade')
    reserved=[d['cases'][k] for group in d['pairs']['reserved'] for k in group]
    raws={m:p.read(OUT/(m+'_raw.json')) for m in MODELS};scores={}
    expected={c['key'] for c in reserved+d['regression']}
    for m,raw in raws.items():
        if set(raw['cases'])!=expected or raw['design']!=sig or set(raw['swaps'])!={c['key'] for c in reserved}:
            raise ValueError('Incomplete comparison')
        if raw['adapter']!=(d['parent_sha'] if m=='parent' else p.read(OUT/'train.json')['adapter_sha']):raise ValueError('Mismatched checkpoint')
        counts=panel(reserved,raw,grades)
        for arm in ['direct','dialogue','swapped']:
            both=0;correct=0
            for pos,neg in d['pairs']['reserved']:
                pair_grades=[]
                for k,opposite in [(pos,neg),(neg,pos)]:
                    if arm=='swapped':
                        sw=raw['swaps'][k];a=sw['reply'];frozen=raws['parent']['cases'][opposite]['turns'][2]
                        if sw['donor']!=opposite or a['history']!=frozen['history'] or a['prompt_sha']!=frozen['prompt_sha']:
                            raise ValueError('History comparison mismatch')
                    else:a=raw['cases'][k]['direct'] if arm=='direct' else raw['cases'][k]['turns'][2]
                    pair_grades.append(grades[text_key(k,a['text'])]=='correct')
                both+=int(all(pair_grades));correct+=sum(pair_grades)
            counts[arm+'_pairs']=both
            if arm=='swapped':counts['swapped_correct']=correct
        source_ids={c['video_id'] for c in reserved}
        catalog={c['key']:c['category'] for c in d['regression']}
        counts['source_id_total']=len(source_ids)
        counts['source_ids_correct']=sum(raw['cases'][k]['category']['text']==catalog[k] for k in source_ids)
        scores[m]=dict(reserved=counts,regression=panel(d['regression'],raw,grades))
    base,new=scores['parent'],scores['candidate'];checks={}
    previous=p.read(first.OUT/'results.json')['scores']['parent']['regression']
    for field,old_field in [('direct_correct','direct'),('dialogue_correct','dialogue'),('exact_ids','id'),
                            ('direct_accusations','direct_accusations'),('dialogue_accusations','dialogue_accusations')]:
        if base['regression'][field]!=previous[old_field]:raise ValueError('Frozen baseline grading changed')
    checks['reserved_direct_recall_improves']=new['reserved']['direct_shoulder']>base['reserved']['direct_shoulder']
    checks['reserved_dialogue_recall_preserved']=new['reserved']['dialogue_shoulder']>=base['reserved']['dialogue_shoulder']
    for group in ['reserved','regression']:
        for arm in ['direct','dialogue']:
            field=arm+'_accusations';checks[group+'_'+field+'_nonincreasing']=new[group][field]<=base[group][field]
    return dict(completed=True,gate_passed=all(checks.values()),checks=checks,scores=scores,design=sig,
                grade_sha=p.digest(OUT/'grades.json'),raw_sha={m:p.digest(OUT/(m+'_raw.json')) for m in MODELS},
                deployment=False),raws,grades


def inline_frame(path):
    return '<img loading="lazy" alt="Sampled source frames in time order" src="data:image/jpeg;base64,'+base64.b64encode(path.read_bytes()).decode()+'">'


def report(d):
    result,raws,grades=score(d);summary=p.read(OUT/'interpretation.json')
    boxes=p.read(OUT/'box_review.json')
    body=['<h1>Hard-shoulder recognition across camera views</h1>','<p>'+escape(summary['finding'])+'</p>']
    for name,title in [('reserved','Two reserved views, four intervals'),('regression','Eleven previously examined whole videos')]:
        body.append('<h2>'+title+'</h2>');rows=[]
        for m in MODELS:
            r=result['scores'][m][name];ratio=lambda a,b:f'{r[a]}/{r[b]}'
            rows.append([m.title(),ratio('direct_shoulder','shoulders'),ratio('dialogue_shoulder','shoulders'),ratio('direct_accusations','ordinary'),
                         ratio('dialogue_accusations','ordinary'),ratio('direct_correct','n'),ratio('dialogue_correct','n'),ratio('exact_ids','catalog_ids') if r['catalog_ids'] else '—'])
        body.append(table(['Adapter','Shoulder recall, direct','Shoulder recall, dialogue','False accusations, direct','False accusations, dialogue','All types, direct','All types, dialogue','Exact numbered ID'],rows))
    body+=['<h2>Recognizing both intervals from the same camera</h2>',
           table(['Adapter','Direct','Own dialogue','Opposing frozen history'],[[m.title(),*(str(result['scores'][m]['reserved'][a+'_pairs'])+'/2' for a in ['direct','dialogue','swapped'])] for m in MODELS]),
           '<p>Each view contributes one pass and one ordinary interval of equal duration. A pair earns one point only when both final answers are correct. The opposing-history test keeps the words of the parent’s dialogue about the other interval and replaces the video. Own-dialogue results use each model’s own preceding answers.</p>',
           '<h2>Training and independence</h2>',
           '<p>'+escape(d['selection'])+'</p><p>'+escape(summary['limitations'])+'</p>',
           '<p>The reserved windows were derived from videos 5.1 and 5.5. Both full videos are also in the eleven-clip regression. Each panel is reported separately. The source category applies to the whole video. Interval behavior was reviewed visually by the assistant. Exact numbered IDs are scored only for whole videos with supplied ground truth.</p>',
           '<p>Semantic grades compare the complete final answer to the visible behavior and the supplied class. Partial or unclear answers receive no strict credit. Ordinary clips with a specific violation claim count as false accusations. Grading used clip and answer text with adapter identity hidden; identical previously graded answers retain their grades.</p>',
           '<p>'+escape(d['gate'])+'</p>',table(['Predeclared check','Outcome'],[(k.replace('_',' '),'Pass' if v else 'Miss') for k,v in result['checks'].items()])]
    body+=['<h3>Numbered IDs on the two complete reserved source videos</h3>',
           table(['Adapter','Exact catalog ID'],[[m.title(),str(result['scores'][m]['reserved']['source_ids_correct'])+'/2'] for m in MODELS])]
    for split,title in [('reserved','Reserved interval evidence'),('train','Training interval evidence')]:
        body.append('<h2>'+title+'</h2>')
        for grp in d['pairs'][split]:
            for k in grp:
                c=d['cases'][k];expected='Visible shoulder pass' if c['event'] else 'Ordinary traffic near the edge line'
                body+=['<details><summary>'+escape(f"{c['video_id']} · frames {c['first']}–{c['last']} · {expected}")+'</summary>',inline_frame(OUT/'frames'/(k+'.jpg'))]
                if split=='reserved':
                    body.append('<p>The source annotation marks the tracked vehicle in '+str(boxes[k]['frames_with_annotated_vehicle'])+' of '+str(c['frames'])+' frames. The model received the unmarked footage.</p>')
                    for m,raw in raws.items():
                        e=raw['cases'][k];rows=[]
                        for arm,a in [('Direct',e['direct']),('Scene',e['turns'][0]),('Actor',e['turns'][1]),('Follow-up',e['turns'][2]),('Opposing history',raw['swaps'][k]['reply'])]:
                            rows.append([arm,a['text'],grades[text_key(k,a['text'])] if arm not in ('Scene','Actor') else ''])
                        rows.append(['Constrained class ID',e['category']['text'],'unscored on intervals'])
                        body+=['<h3>'+m.title()+'</h3>',table(['Question','Raw answer','Category grade'],rows)]
                else:body.append('<p>'+escape(c['targets'][0])+'</p>')
                body.append('</details>')
    body+=['<h2>Whole-video regression answers</h2>']
    for c in d['regression']:
        k=c['key'];body+=['<details><summary>'+escape(k+' · '+c['category'])+'</summary>']
        rows=[]
        for m,raw in raws.items():
            e=raw['cases'][k]
            for arm,a in [('Direct',e['direct']),('Dialogue',e['turns'][2])]:
                rows.append([m.title(),arm,a['text'],grades[text_key(k,a['text'])],e['category']['text']])
        body+=[table(['Adapter','Mode','Raw answer','Grade','Predicted ID'],rows),'</details>']
    style='body{max-width:1120px;margin:2em auto;padding:0 1em;color:#1b2e3b;font:16px/1.48 system-ui}table{border-collapse:collapse;margin:1em 0;display:block;overflow:auto}td,th{border:1px solid #b4c1c5;padding:.5em;text-align:left}th{background:#e5edf0}summary{cursor:pointer;padding:.65em 0;font-weight:600}details{border-top:1px solid #c8d0d4}img{max-width:100%;height:auto}'
    temp=OUT/'report.partial';temp.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Camera-paired SAMA-8B evaluation</title><style>'+style+'</style><main>'+''.join(body)+'</main></html>');temp.replace(OUT/'report.html')
    save_json(OUT/'results.json',result)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=['frames','blind','assemble','score','report']);arg=ap.parse_args().stage
    d=p.read(OUT/'design.json')
    if arg=='frames':frames(d)
    elif arg=='blind':
        known=reviewed_grades()
        for k,(vid,s) in sorted(blind_keys().items(),key=lambda t:(t[1][0],t[0])):
            if k not in known:print(k,vid,s)
    elif arg=='assemble':
        if not p.read(OUT/'evaluate.json')['completed']:raise ValueError('Evaluation incomplete')
        known=reviewed_grades();save_json(OUT/'grades.json',{k:known[k] for k in blind_keys()})
    elif arg=='score':print(score(d)[0])
    else:report(d)
