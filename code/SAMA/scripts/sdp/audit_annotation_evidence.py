#!/usr/bin/env python3
"""Flag development annotations needing evidence/context review; never rewrite labels."""
import collections
import csv
import html
import json
import re
from pathlib import Path
from resume_work import SDP
from finetune_8b_v2_pilot import OUT as SPLITS,category_menu
from test_sama_videos import save_json

OUT=SDP/'SDP-sama/annotation_evidence_audit'


def evidence_flags(row):
    answers=' '.join(message['content'] for message in row['messages'] if message['role']=='assistant')
    plates=sorted(set(re.findall(r'\bplate(?:\s+number)?\s*[(:#-]?\s*(\d+)',answers,re.I)))
    flags=[]
    if row['class_id'] in ['SDP-02','SDP-08']:flags.append('cause_or_condition_evidence_needs_review')
    if plates:flags.append('confirm_identifier_is_annotation_label_or_visible_plate')
    return flags,plates


def main():
    OUT.mkdir(exist_ok=True)
    rows=[json.loads(line) for split in ['train','validation'] for line in (SPLITS/(split+'.jsonl')).read_text().splitlines()]
    names=dict(line.split(': ',1) for line in category_menu().splitlines());review=[];frequencies=collections.Counter()
    prior={}
    queue=OUT/'review_queue.csv'
    if queue.exists():
        with queue.open(newline='') as stream:
            prior={(row['video_id'],row['split'],row['reference_category_id']):row for row in csv.DictReader(stream)}
    for row in rows:
        flags,plates=evidence_flags(row)
        frequencies.update(plates)
        if not flags:continue
        entry=dict(video_id=row['video_id'],split=row['split'],reference_category=names[row['class_id']],
            reference_category_id=row['class_id'],review_flags='; '.join(flags),
            source_video_sha256=row['source_video_sha256'],
            reference_scene=row['messages'][1]['content'],reference_followup=row['messages'][7]['content'],
            identifiers=', '.join(plates),review_visual_evidence='',review_source_context='',
            reviewed_vehicle_track='',event_start_frame='',event_end_frame='',evidence_key_frame='',review_notes='')
        old=prior.get((row['video_id'],row['split'],row['class_id']),{})
        if old.get('source_video_sha256') in [None,'',row['source_video_sha256']]:
            for field in ['review_visual_evidence','review_source_context','reviewed_vehicle_track','event_start_frame','event_end_frame','evidence_key_frame','review_notes']:
                entry[field]=old.get(field,'')
        review.append(entry)
    columns=list(review[0]) if review else []
    with (OUT/'review_queue.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(review)
    report=dict(scope='Training and validation annotation audit; the previous test set is not used',
        sources=len(rows),flagged_sources=len(review),
        cause_condition_reviews=sum('cause_or_condition' in row['review_flags'] for row in review),
        identifier_role_reviews=sum('confirm_identifier' in row['review_flags'] for row in review),
        identifier_source_frequencies=dict(frequencies),
        normal_training_sources=sum(row['split']=='train' and int(row['class_id'][-2:])>=18 for row in rows),
        normal_validation_sources=sum(row['split']=='validation' and int(row['class_id'][-2:])>=18 for row in rows),
        labels_modified=False,annotations_marked_verified=False,reviewer_event_times_created=0,
        interpretation=['A flag does not establish that an annotation is incorrect.',
            'Unsafe-tire condition and mobile-phone distraction need visible supporting evidence or attributed source context.',
            'Loss of control, close following and collisions can occur under several supplied categories.',
            'Repeated plate-like identifiers may be annotation-local labels; do not assume they are OCR ground truth.'],
        review_queue=str(OUT/'review_queue.csv'))
    context=OUT/'evidence_context.json'
    if context.exists():report['evidence_context']=json.loads(context.read_text())
    save_json(OUT/'results.json',report)
    esc=lambda value:html.escape(str(value))
    text='<!doctype html><meta charset="utf-8"><title>SHAHEEN annotation evidence audit</title><style>body{font:16px system-ui;max-width:1200px;margin:40px auto}table{border-collapse:collapse}td,th{border:1px solid #ccd;padding:10px;text-align:left}aside{padding:16px;background:#fff0c8}img{max-width:100%}</style><h1>Annotation evidence audit</h1><aside>Labels are preserved. Flags request evidence review; they do not declare the annotations wrong. No event intervals or reviewed facts are generated.</aside>'
    text+='<p>'+str(len(rows))+' development sources; '+str(len(review))+' flagged. '+str(report['cause_condition_reviews'])+' need cause/condition review and '+str(report['identifier_role_reviews'])+' need identifier-role confirmation.</p><p><a href="review_queue.csv">Download review CSV</a></p><ul>'+''.join('<li>'+esc(line)+'</li>' for line in report['interpretation'])+'</ul>'
    text+='<table><tr><th>Video</th><th>Supplied category</th><th>Review question</th><th>Supplied scene description</th></tr>'
    for row in review:text+='<tr>'+''.join('<td>'+esc(row[key])+'</td>' for key in ['video_id','reference_category','review_flags','reference_scene'])+'</tr>'
    text+='</table>'
    samples=OUT/'sample_review.json'
    if samples.exists():
        text+='<h2>Sampled-frame observations</h2>'
        for row in json.loads(samples.read_text())['observations']:
            text+='<p><b>'+esc(row['video_id'])+': </b>'+esc(row['observation'])+'</p>'
    for path in sorted(OUT.glob('*.jpg')):text+='<h2>'+esc(path.stem)+'</h2><img src="'+esc(path.name)+'" alt="Sampled source frames, not verified event intervals">'
    (OUT/'report.html').write_text(text);print(json.dumps(report,indent=2))


if __name__=='__main__':main()
