#!/usr/bin/env python3
"""Render the pilot's generated validation answers without accessing its test set."""
import html
import json
import csv

from finetune_8b_v2_pilot import OUT, category_menu
from test_sama_videos import save_json


def main():
    result=json.loads((OUT/'pilot_result.json').read_text())
    baseline=json.loads((OUT/'validation_step_0000.json').read_text())
    candidate=result['validation_quality']
    names=dict(line.split(': ',1) for line in category_menu().splitlines())
    sources={row['video_id']:row for row in (json.loads(line) for line in (OUT/'validation.jsonl').read_text().splitlines())}
    queue=OUT/'validation_review_queue.csv'
    columns=['video_id','video_path','reference_category_id','reference_category','predicted_category_id',
        'model_answer','label_confirmed','corrected_category_id','event_start_frame','event_end_frame',
        'evidence_key_frame','target_vehicle','review_notes']
    with queue.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        ordered=sorted(candidate['predictions'],key=lambda row:(int(row['reference'][-2:])<18,row['predicted']==row['reference'],row['video_id']))
        for row in ordered:
            writer.writerow(dict(video_id=row['video_id'],video_path=sources[row['video_id']]['video'],
                reference_category_id=row['reference'],reference_category=names[row['reference']],
                predicted_category_id=row['predicted'] or '',model_answer=row['answer']))
    earlier={row['video_id']:row for row in baseline['predictions']}
    escaped=lambda value:html.escape(str(value))
    table=''
    for row in candidate['predictions']:
        previous=earlier[row['video_id']]
        status='Correct' if row['predicted']==row['reference'] else 'Incorrect' if row['predicted'] else 'Invalid format'
        table+='<tr>'+''.join('<td>'+escaped(value)+'</td>' for value in [row['video_id'],row['reference']+' '+names[row['reference']],previous['answer'],row['answer'],status])+'</tr>'
    metrics=lambda item:f"{item['correct']}/{item['videos']} labels correct; {item['normal_false_positives']}/{item['normal_videos']} normal clips flagged as violations; {item['invalid_outputs']} invalid outputs"
    report='''<!doctype html><html lang="en"><meta charset="utf-8"><title>SHAHEEN 8B pilot</title>
<style>body{font:16px system-ui;max-width:1200px;margin:40px auto;padding:0 20px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd;padding:10px;text-align:left}aside{padding:16px;background:#fff0c8}p{line-height:1.5}</style>
<h1>SHAHEEN SAMA-8B: short v2 pilot</h1><aside>Experimental adapter remains unavailable in SHAHEEN. These validation clips guided checkpoint selection; these counts are not independent test accuracy. Exact category-ID scoring also measures output-format following; the original model was not trained to emit this schema.</aside>'''
    report+='<p>Original base: '+escaped(metrics(baseline))+'</p><p>Selected pilot candidate: '+escaped(metrics(candidate))+'</p>'
    report+='<p>Fresh original 8B initialization; '+str(result['optimizer_steps'])+' optimizer updates. Classification uses video features without reference-answer history. Frozen vision and mask modules. No temporal localization training. The fresh test split was not opened.</p>'
    report+='<table><thead><tr><th>Video</th><th>Reference category</th><th>Base answer</th><th>Candidate answer</th><th>Result</th></tr></thead><tbody>'+table+'</tbody></table></html>'
    (OUT/'pilot_report.html').write_text(report)
    summary=dict(experiment='SAMA-8B SHAHEEN v2 pilot',technical_run_completed=result['passed'],
        optimizer_steps=result['optimizer_steps'],baseline={k:v for k,v in baseline.items() if k!='predictions'},
        selected_candidate={k:v for k,v in candidate.items() if k!='predictions'},
        deployed=False,test_evaluated=False,temporal_localization_trained=False,
        report=str(OUT/'pilot_report.html'),review_queue=str(queue),adapter=result['adapter'])
    save_json(OUT/'pilot_summary.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
