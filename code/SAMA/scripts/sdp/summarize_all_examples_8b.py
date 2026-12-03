#!/usr/bin/env python3
"""Verify the finished audit and export compact metrics for SHAHEEN."""
from collections import Counter
import copy
import csv
import html
import io
import json
import re

import evaluate_all_8b_v8 as audit
import prepare_8b_v8 as data
from test_sama_videos import save_json


def main():
    manifest=audit.preflight();root=audit.OUT;result=data.read(root/'results.json')
    if not result.get('technical_checks_passed') or result['manifest_sha256']!=data.digest(root/'manifest.json'):
        raise ValueError('Complete the fixed-model audit first.')
    for case in manifest['cases']:
        if data.digest(case['source'])!=case['source_video_sha256']:raise ValueError('Source video bytes changed.')
    for variant,name in [('v6','reference_v6.json'),('v8','selected_evaluation.json')]:
        expected=data.read(data.OUT/name)
        old={p['source_sha256']:p for p in expected['predictions']}
        rows=[p for p in result['predictions'] if p['variant']==variant and p['split']=='validation']
        for row in rows:
            ref=old[row['source_sha256']]
            if row['category_prediction']!=ref['category_prediction']:raise ValueError('Reused validation category changed.')
            for arm in ['direct','generic','scene','followup']:
                if row[arm]['model_output']!=ref[arm]['model_output']:raise ValueError('Reused validation text changed.')
        if len(rows)!=15:raise ValueError('Incomplete reused validation.')
    distributions={}
    for variant in audit.VARIANTS:
        rows=[p for p in result['predictions'] if p['variant']==variant]
        distributions[variant]={arm:dict(Counter(p['category_prediction'] if arm=='category' else p[arm]['category'] or 'UNMAPPED' for p in rows))
                                for arm in ['category','direct','generic','followup']}
    summary={key:copy.deepcopy(result[key]) for key in ['technical_checks_passed','manifest_sha256','metrics','fresh_model_replies',
        'reused_model_replies','missing_sources','heldout_disclosure','open_ended_scoring','training_performed',
        'checkpoint_selection_performed','shaheen_model_changed','production_approved']}
    # The legacy training helper calls unmapped normal text 'abstention'. A
    # nonresponsive answer is unresolved; it is not verified safe abstention.
    for values in summary['metrics'].values():
        for metrics in values.values():
            for arm in ['direct','generic','followup']:
                metrics[arm+'_normal_unresolved_answers']=metrics.pop(arm+'_normal_abstentions')
            metrics['binary_event_balanced_accuracy']=.5*(metrics['event_detections']/metrics['event_videos']+
                (metrics['normal_videos']-metrics['normal_category_false_positives'])/metrics['normal_videos'])
    references=data.read(root/'references.json')
    counts=Counter(r['category'] for r in references.values() if r['split']=='train')
    majority=sorted(counts,key=lambda c:(-counts[c],c))[0]
    summary['training_majority_baseline']=dict(category=majority,category_name=manifest['categories'][majority],
        selection='Most frequent supplied category in the fixed training split; no video input or held-out label selection.',
        metrics={split:dict(videos=sum(r['split']==split for r in references.values()),
                           category_correct=sum(r['split']==split and r['category']==majority for r in references.values()))
                 for split in data.SPLITS})
    summary.update(videos=len(manifest['cases']),adapter_sha256=manifest['adapter_sha256'],
        automatic_normal_claims_require_manual_review=True,prediction_distributions=distributions,
        source_hashes_reverified=True,validation_reuse_verified=True,
        interpretation='Descriptive audit of fixed checkpoints. Training and pooled accuracy are not deployment reliability. No model was selected or deployed from this audit.')
    review_path=root/'qualitative_review.json'
    review=data.read(review_path) if review_path.exists() else {}
    if review.get('complete'):
        expected={(p['case_id'],p['variant'],arm):p for p in result['predictions'] if not p['has_violation']
                  for arm in ['direct','generic','followup']}
        reviewed={}
        for item in review['records']:
            key=(item['case_id'],item['variant'],item['arm']);row=expected.get(key)
            if (row is None or key in reviewed or item['raw_model_output']!=row[item['arm']]['model_output']
                    or item['reference_category']!=row['reference_category']
                    or (item['manual_violation_claim'] is not None and type(item['manual_violation_claim']) is not bool)):
                raise ValueError('Manual normal-answer review mismatches saved inference.')
            reviewed[key]=item
        if set(reviewed)!=set(expected):raise ValueError('Incomplete normal-answer text review.')
        summary['automatic_normal_claims_require_manual_review']=False
        summary['normal_answer_text_review']=dict(replies=len(reviewed),reviewer=review['reviewer'],
            footage_independently_reassessed=False,review_sha256=data.digest(review_path),
            false_claims={v:{a:sum(k[1]==v and k[2]==a and r['manual_violation_claim'] is True for k,r in reviewed.items())
                             for a in ['direct','generic','followup']} for v in audit.VARIANTS})
    for variant in audit.VARIANTS:
        stream=io.StringIO();writer=csv.writer(stream);categories=sorted(manifest['categories'])
        writer.writerow(['split','reference']+categories)
        for split in data.SPLITS:
            for category in categories:
                rows=[p for p in result['predictions'] if p['variant']==variant and p['split']==split and p['reference_category']==category]
                writer.writerow([split,category]+[sum(p['category_prediction']==guess for p in rows) for guess in categories])
        (root/('confusion_'+variant+'.csv')).write_text(stream.getvalue())
    save_json(root/'summary.json',summary)
    # Keep filtering functional under SHAHEEN's script-src 'self' policy and
    # when the report and its sibling script are opened directly from disk.
    report=root/'report.html';text=report.read_text()
    if 'rel="icon"' not in text:
        text=text.replace('<title>','<link rel="icon" type="image/svg+xml" href="/assets/branding/shaheen-mark.svg"><title>',1)
    if 'id="annotation-limits"' not in text:
        text=text.replace('<h1>All-example SAMA-8B comparison</h1>',
            '<h1>All-example SAMA-8B comparison</h1><p id="annotation-limits"><b>Annotation limits:</b> Scores measure agreement with supplied category labels. Phone distraction and unsafe-tire causes have not been independently confirmed as visible in the footage. This is not verified visual-cause accuracy.</p>')
    if 'id="majority-baseline"' not in text:
        baseline=summary['training_majority_baseline']
        rows='; '.join(s+': '+str(v['category_correct'])+'/'+str(v['videos']) for s,v in baseline['metrics'].items())
        note='<p id="majority-baseline"><b>Nonvisual training-prior baseline:</b> Always predicting '+html.escape(majority+' '+baseline['category_name'])+' gives '+html.escape(rows)+'. This category was selected from training frequencies only.</p>'
        text=text.replace('<h2>Actual model answers</h2>',note+'<h2>Actual model answers</h2>')
    if summary.get('normal_answer_text_review') and 'id="normal-text-review"' not in text:
        reviewed=summary['normal_answer_text_review']
        note='<p id="normal-text-review"><b>Normal-answer text review:</b> '+str(reviewed['replies'])+' replies were checked by Codex against supplied normal labels, not by a human adjudicator. Violations asserted (direct / generic / follow-up): '+html.escape(str(reviewed['false_claims']))+'. The footage labels were not independently reassessed.</p>'
        text=text.replace('<h2>Actual model answers</h2>',note+'<h2>Actual model answers</h2>')
    scripts=re.findall(r'<script>(.*?)</script>',text,re.S)
    if scripts:
        if len(scripts)!=1:raise ValueError('Unexpected report script layout.')
        (root/'filter.js').write_text(scripts[0]+'\n')
        text=text.replace('<script>'+scripts[0]+'</script>','<script src="filter.js" defer></script>')
    elif not (root/'filter.js').is_file():raise ValueError('Missing report filter script.')
    report.write_text(text)
    print(json.dumps(dict(verified=True,videos=summary['videos'],fresh=summary['fresh_model_replies'],reused=summary['reused_model_replies'])))


if __name__=='__main__':main()
