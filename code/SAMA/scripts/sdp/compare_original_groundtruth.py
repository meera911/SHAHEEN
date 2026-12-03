#!/usr/bin/env python3
"""Read-only comparison of saved SAMA outputs with untouched original annotations.

No model imports, GPU use, reviewer edits, regenerated answers or retraining.
Every input is copied and fingerprinted for later comparison after label changes.
"""
import argparse
import collections
import csv
from datetime import datetime
import hashlib
import html
import json
from pathlib import Path
import re
import sys
from zoneinfo import ZoneInfo

SDP=Path(__file__).resolve().parents[3]
ROOT=SDP/'SDP-sama'
sys.path.insert(0,str(SDP/'SAMA/cctvgpt'))
from regulations import worksheet


def key(value):return re.sub(r'\s+','',str(value))
def category(video):return 'SDP-'+key(video).split('.')[0].zfill(2)
def clean(text):return ' '.join(str(text).replace('<video>','').split())
def tokens(text):return re.findall(r'\w+',re.sub(r'<[^>]+>|\[SEG\]',' ',str(text)).casefold())


def overlap(reference,prediction):
    a,b=tokens(reference),tokens(prediction)
    shared=sum((collections.Counter(a)&collections.Counter(b)).values())
    token_f1=2*shared/(len(a)+len(b)) if a or b else 0
    previous=[0]*(len(b)+1)
    for word in a:
        current=[0]
        for i,other in enumerate(b,1):
            current.append(previous[i-1]+1 if word==other else max(previous[i],current[-1]))
        previous=current
    rouge=2*previous[-1]/(len(a)+len(b)) if a or b else 0
    return dict(token_f1=token_f1,rouge_l_f1=rouge,normalized_exact=a==b)


def classification_metrics(rows):
    normal=[r for r in rows if int(r['reference'][-2:])>=18]
    events=[r for r in rows if int(r['reference'][-2:])<18]
    valid=lambda value: value in {f'SDP-{i:02d}' for i in range(1,21)}
    is_event=lambda value: valid(value) and int(value[-2:])<18
    correct=sum(r['reference']==r['predicted'] for r in rows)
    tp=sum(is_event(r['predicted']) for r in events)
    fp=sum(is_event(r['predicted']) for r in normal)
    return dict(videos=len(rows),correct=correct,agreement=correct/len(rows),
        event_videos=len(events),event_category_correct=sum(r['reference']==r['predicted'] for r in events),
        normal_videos=len(normal),normal_category_correct=sum(r['reference']==r['predicted'] for r in normal),
        normal_false_positives=fp,normal_invalid=sum(not valid(r['predicted']) for r in normal),
        invalid_outputs=sum(not valid(r['predicted']) for r in rows),
        event_presence_true_positives=tp,event_presence_recall=tp/len(events) if events else None,
        event_presence_precision=tp/(tp+fp) if tp+fp else None,
        event_invalid=sum(not valid(r['predicted']) for r in events),
        observed_false_negatives=sum(valid(r['predicted']) and not is_event(r['predicted']) for r in events))


class Comparison:
    def __init__(self,out):
        self.out=out;out.mkdir(parents=True,exist_ok=True)
        self.inputs={};self.answers=[];self.categories=[]

    def frozen(self,path):
        path=Path(path);relative=str(path.relative_to(SDP))
        content=path.read_bytes();digest=hashlib.sha256(content).hexdigest()
        dest=self.out/'inputs'/relative
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()!=digest:
            raise ValueError('An input changed since this comparison snapshot; use a new output directory: '+relative)
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(content);dest.chmod(0o444)
        self.inputs[relative]=dict(sha256=digest,bytes=len(content),snapshot=str(dest.relative_to(self.out)))
        return content

    def read(self,path):return json.loads(self.frozen(path))
    def lines(self,path):return [json.loads(line) for line in self.frozen(path).decode().splitlines() if line.strip()]

    def compare(self):
        annotations=self.lines(SDP/'Annotations/SAMA_MultiTurn_Annotations-2.jsonl')
        self.frozen(SDP/'Annotations/SAMA_MultiTurn_Annotations-2.xlsx')
        self.frozen(SDP/'Annotations/Violations.xlsx')
        refs={key(r['video_id']):r for r in annotations}
        if len(refs)!=len(annotations):raise ValueError('Duplicate original annotation video IDs.')
        self.refs=refs
        dataset=self.read(ROOT/'dataset.json')['videos']
        available={key(r['video_id']) for r in dataset}
        self.names={category(r['video_id']):r['reference']['violation_type'] for r in dataset}
        expected={(key(r['video_id']),str(i//2+1)):(clean(r['messages'][i]['content']),clean(r['messages'][i+1]['content']))
                  for r in annotations for i in range(0,len(r['messages']),2)}
        spreadsheet=worksheet(self.out/'inputs/Annotations/SAMA_MultiTurn_Annotations-2.xlsx')
        sheet={};mismatches=[]
        for row in spreadsheet[1:]:
            if not row[0]:continue
            identity=(key(row[0]),str(int(float(row[1]))))
            if identity in sheet:raise ValueError('Duplicate spreadsheet video/turn.')
            sheet[identity]=(clean(row[2]),clean(row[3]))
        for identity in sorted(set(expected)|set(sheet)):
            if expected.get(identity)!=sheet.get(identity):mismatches.append(identity)
        self.reference_check=dict(annotation_videos=len(refs),matched_source_videos=len(available&set(refs)),
            missing_annotated_video_ids=sorted(set(refs)-available),annotation_qa_pairs=len(expected),
            spreadsheet_qa_pairs=len(sheet),jsonl_xlsx_mismatches=mismatches,
            source_sha256=self.inputs['Annotations/SAMA_MultiTurn_Annotations-2.jsonl']['sha256'])
        if mismatches:raise ValueError('Original JSONL and XLSX disagree; inspect before scoring.')
        splits={name:self.lines(ROOT/'multiturn_8b_v2'/(name+'.jsonl')) for name in ['train','validation','test','development']}
        for rows in splits.values():
            for row in rows:self.verify_reference(row['video_id'],row['messages'])
        self.validation_ids={key(r['video_id']) for r in splits['validation']}
        evaluation=self.read(ROOT/'multiturn_8b_v4/evaluation.json')
        self.comparison={}
        for version in ['base','v3','v4']:
            predictions=evaluation['comparison'][version]['predictions']
            if {key(r['video_id']) for r in predictions}!=self.validation_ids or len(predictions)!=15:
                raise ValueError('Development comparisons do not have identical video coverage.')
            rs=self.add_categories(predictions,version,'development_15','Constrained 20-ID decoding')
            self.comparison[version]=classification_metrics(rs)
        v2=self.read(ROOT/'multiturn_8b_v2/validation_step_0024.json')
        if {key(r['video_id']) for r in v2['predictions']}!=self.validation_ids:raise ValueError('V2 cohort differs.')
        rs=self.add_categories(v2['predictions'],'v2','development_15_v2_protocol','Unconstrained category formatting; not matched decoding')
        self.v2=classification_metrics(rs)
        self.test_metrics={}
        for p in sorted((ROOT/'multiturn_8b_v3/fresh_test').glob('*.classification.json')):
            r=self.read(p)
            for version,field in [('base','base'),('v3','adapted')]:
                self.add_categories([dict(r,predicted=r[field])],version,'historical_test_14','Constrained 20-ID decoding')
        test_ids={key(r['video_id']) for r in splits['test']}
        for version in ['base','v3']:
            rs=[r for r in self.categories if r['version']==version and r['cohort']=='historical_test_14']
            if len(rs)!=14 or {key(r['video_id']) for r in rs}!=test_ids:raise ValueError('Historical test coverage changed.')
            self.test_metrics[version]=classification_metrics(rs)
        # Original free-running answers are preserved, with no semantic relabeling.
        for r in self.read(ROOT/'multiturn_8b/heldout_predictions.json'):
            self.verify_reference(r['video_id'],r['reference'])
            for version,field in [('base','base'),('v1','adapted')]:
                for turn,answer in enumerate(r[field]):self.add_answer(r['video_id'],version,'v1_historical_17',turn,answer)
        for p in sorted((ROOT/'multiturn_8b_v3/fresh_test').glob('*.conversation.json')):
            r=self.read(p);self.verify_reference(r['video_id'],r['reference'])
            for version,field in [('base','base'),('v3','adapted')]:
                for turn,answer in enumerate(r[field]):self.add_answer(r['video_id'],version,'historical_test_14_chat6',turn,answer)
        for version in ['v3','v4']:
            for p in sorted((ROOT/'multiturn_8b_v4/development_evaluation').glob('*.'+version+'.conversation.json')):
                r=self.read(p)
                for turn,pair in enumerate(r['turns']):
                    if clean(pair['question'])!=clean(refs[key(r['video_id'])]['messages'][turn*2]['content']):
                        raise ValueError('Development chat question differs from original reference.')
                    self.add_answer(r['video_id'],version,'development_15_chat6',turn,pair['answer'])
        self.caption_metrics={};self.caption_conditions=[]
        for video in sorted(available,key=lambda v:tuple(map(int,v.split('.')))):
            pair={}
            for version in ['4b','8b']:
                p=next((ROOT/('video_tests_'+version)).glob(video.replace('.','. ')+'.json'),None)
                # File naming is space-normalized in the source datasets.
                if p is None:p=next((p for p in (ROOT/('video_tests_'+version)).glob('*.json') if key(p.stem)==video),None)
                if p is None:raise ValueError('Missing saved baseline caption: '+version+' '+video)
                value=self.read(p);pair[version]=value
                scenes=[r for r in value['predictions'] if r.get('track_id') is None]
                if len(scenes)!=1 or value.get('reference_used_as_input') is not False:raise ValueError('Unexpected scene inference protocol.')
                self.add_answer(video,'SAMA-'+version.upper(),'baseline_scenes_171',0,scenes[0]['prediction'],scenes[0]['question'])
            fields=['frame_indices','generation','crop_bounds','mask_resize','view','prompt_style','dense_frame_policy','video']
            unequal=[field for field in fields if pair['4b'].get(field)!=pair['8b'].get(field)]
            if pair['4b']['predictions'][0]['question']!=pair['8b']['predictions'][0]['question']:unequal.append('question')
            self.caption_conditions.append(dict(video_id=video,matched=not unequal,different_fields=unequal))
        for version in ['SAMA-4B','SAMA-8B']:
            rs=[r for r in self.answers if r['version']==version and r['cohort']=='baseline_scenes_171']
            self.caption_metrics[version]=dict(videos=len(rs),mean_rouge_l_f1=sum(r['rouge_l_f1'] for r in rs)/len(rs),
                mean_token_f1=sum(r['token_f1'] for r in rs)/len(rs),normalized_exact=sum(r['normalized_exact'] for r in rs),
                metric_scope='Word overlap with original scene answers; not semantic accuracy.')
        self.mask_metrics={version:self.read(ROOT/('full_masks_'+version) / 'summary.json') for version in ['4b','8b']}
        self.inventory={}
        for version,folder in [('v1','multiturn_8b'),('v2','multiturn_8b_v2'),('v3','multiturn_8b_v3'),('v4','multiturn_8b_v4')]:
            training=self.read(ROOT/folder/('pilot_result.json' if version=='v2' else 'train_result.json'))
            self.inventory[version]={k:training[k] for k in ['optimizer_steps','selected_optimizer_step','initial_validation_loss','validation_loss'] if k in training}
            self.inventory[version]['quality_review']=self.read(ROOT/folder/'quality_review.json')
        self.transitions=[]
        ids=sorted(self.validation_ids,key=lambda v:tuple(map(int,v.split('.'))))
        for video in ids:
            r={r['version']:r for r in self.categories if key(r['video_id'])==video and r['cohort']=='development_15'}
            a=r['v3']['predicted']==r['v3']['reference'];b=r['v4']['predicted']==r['v4']['reference']
            self.transitions.append(dict(video_id=video,reference=r['v3']['reference'],v3=r['v3']['predicted'],v4=r['v4']['predicted'],
                change='gained' if b and not a else 'lost' if a and not b else 'both_correct' if a else 'both_wrong'))

    def verify_reference(self,video,messages):
        expected=self.refs[key(video)]['messages']
        if len(messages)<8:raise ValueError('Missing conversation reference turns.')
        for index in range(8):
            if messages[index]['role']!=expected[index]['role'] or clean(messages[index]['content'])!=clean(expected[index]['content']):
                raise ValueError('Saved reference differs from original annotations: '+video)

    def add_categories(self,predictions,version,cohort,protocol):
        result=[]
        for row in predictions:
            video=key(row['video_id']);reference=category(video)
            if video not in self.refs or row['reference']!=reference:raise ValueError('Category reference disagrees with original taxonomy.')
            item=dict(video_id=video,reference=reference,reference_name=self.names[reference],predicted=row['predicted'],
                correct=reference==row['predicted'],version=version,cohort=cohort,protocol=protocol)
            self.categories.append(item);result.append(item)
        return result

    def add_answer(self,video,version,cohort,turn,prediction,inference_question=None):
        original=self.refs[key(video)]['messages'];reference=original[turn*2+1]['content']
        self.answers.append(dict(video_id=key(video),version=version,cohort=cohort,turn=turn+1,
            question=clean(original[turn*2]['content']),inference_question=inference_question or clean(original[turn*2]['content']),
            original_reference=reference,prediction=prediction,**overlap(reference,prediction)))

    def save(self):
        out=self.out
        def csv_file(name,rows):
            with (out/name).open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        csv_file('category_predictions.csv',self.categories)
        csv_file('answer_comparisons.csv',self.answers)
        csv_file('v3_v4_changes.csv',self.transitions)
        csv_file('caption_input_checks.csv',[dict(r,different_fields=';'.join(r['different_fields'])) for r in self.caption_conditions])
        evidence=dict(created_at_dubai=datetime.now(ZoneInfo('Asia/Dubai')).isoformat(),
            reference=self.reference_check,matched_development_15=self.comparison,
            v2_different_decoding_protocol=self.v2,historical_test_14=self.test_metrics,
            baseline_caption_word_overlap=self.caption_metrics,
            baseline_caption_matched_inputs=sum(r['matched'] for r in self.caption_conditions),
            mask_metrics=self.mask_metrics,versions=self.inventory,v3_v4_changes=self.transitions,
            answer_rows=len(self.answers),classification_rows=len(self.categories),
            trained_v5_exists=False,original_annotations_modified=False,
            reviewer_database_used_as_ground_truth=False,gpu_used=False,new_inference_run=False,
            exact_event_frame_ground_truth_available=False,human_pixel_mask_ground_truth_available=False)
        (out/'comparison.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
        self.write_viewer()
        self.write_report(evidence)
        changed=[]
        for rel,meta in self.inputs.items():
            if hashlib.sha256((SDP/rel).read_bytes()).hexdigest()!=meta['sha256']:changed.append(rel)
        if changed:raise ValueError('Inputs changed during comparison: '+str(changed))
        (out/'input_manifest.json').write_text(json.dumps(dict(created_at_dubai=evidence['created_at_dubai'],
            originals_unchanged_at_completion=True,inputs=self.inputs),ensure_ascii=False,indent=2)+'\n')
        print(json.dumps(dict(output=str(out),reference=self.reference_check,matched_development=self.comparison,
            historical_test=self.test_metrics,caption_metrics=self.caption_metrics,
            caption_matched_inputs=evidence['baseline_caption_matched_inputs'],answer_rows=len(self.answers),
            inputs_fingerprinted=len(self.inputs),gpu_used=False),indent=2))

    def write_viewer(self):
        data=json.dumps(self.answers,ensure_ascii=False).replace('<','\\u003c')
        page=r'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Original ground truth and saved answers</title>
<style>body{font:15px/1.6 system-ui;margin:28px;color:#203542}header{position:sticky;top:0;background:white;padding:12px 0}select,input,button{padding:9px;margin:4px}table{width:100%;border-collapse:collapse}th,td{border:1px solid #ccd9dc;padding:12px;text-align:left;vertical-align:top}th{background:#eaf3f1}.small{font-size:13px;color:#526773}td:nth-child(3),td:nth-child(4){width:36%}pre{white-space:pre-wrap;font:inherit}</style>
<header><a href="report.html">Comparison summary</a><h1>Original annotation ↔ saved model answer</h1><p>References and predictions are preserved as saved. No new inference or reviewer edits are used. Word-overlap scores are text diagnostics, not factual accuracy.</p><select id="version"><option value="">All versions</option></select><select id="cohort"><option value="">All cohorts</option></select><select id="turn"><option value="">All turns</option><option>1</option><option>2</option><option>3</option><option>4</option></select><input id="search" placeholder="Video ID or answer text"><button id="previous">Previous</button><button id="next">Next</button><span id="count"></span></header><table><thead><tr><th>Video / model</th><th>Question</th><th>Original ground truth</th><th>Saved prediction</th></tr></thead><tbody id="rows"></tbody></table><script type="application/json" id="data">DATA</script><script>
const data=JSON.parse(document.getElementById('data').textContent);let page=0;const size=20;const $=id=>document.getElementById(id);for(const id of ['version','cohort'])for(const value of [...new Set(data.map(r=>r[id]))].sort()){const option=document.createElement('option');option.value=value;option.textContent=value;$(id).append(option);}function show(){const term=$('search').value.trim().toLowerCase();const matches=data.filter(r=>(!$('version').value||r.version===$('version').value)&&(!$('cohort').value||r.cohort===$('cohort').value)&&(!$('turn').value||r.turn===Number($('turn').value))&&(!term||[r.video_id,r.prediction,r.original_reference].some(x=>x.toLowerCase().includes(term))));page=Math.max(0,Math.min(page,Math.ceil(matches.length/size)-1));$('rows').replaceChildren();for(const r of matches.slice(page*size,(page+1)*size)){const tr=document.createElement('tr');for(const text of [r.video_id+' · '+r.version+'\n'+r.cohort+'\nTurn '+r.turn,r.question+(r.inference_question!==r.question?'\nActual prompt: '+r.inference_question:''),r.original_reference,r.prediction]){const td=document.createElement('td'),p=document.createElement('pre');p.textContent=text;td.append(p);tr.append(td);}$('rows').append(tr);}$('count').textContent=matches.length+' answers · page '+(page+1);$('previous').disabled=page===0;$('next').disabled=(page+1)*size>=matches.length;}for(const id of ['version','cohort','turn','search'])$(id).addEventListener('input',()=>{page=0;show();});$('previous').onclick=()=>{page--;show();};$('next').onclick=()=>{page++;show();};show();</script>'''
        (self.out/'answer_viewer.html').write_text(page.replace('DATA',data))

    def write_report(self,evidence):
        esc=html.escape
        def table(headers,rows):
            return '<table><thead><tr>'+''.join('<th>'+esc(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table>'
        rows=[]
        for version,m in self.comparison.items():
            rows.append([version.upper(),f"{m['correct']}/{m['videos']} ({m['agreement']:.1%})",f"{m['event_category_correct']}/{m['event_videos']}",f"{m['normal_category_correct']}/{m['normal_videos']}",f"{m['normal_false_positives']}/{m['normal_videos']}",f"{m['event_presence_true_positives']}/{m['event_videos']} ({m['event_presence_recall']:.1%})"])
        parts=['''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SAMA versions versus original ground truth</title><style>body{font:16px/1.6 system-ui;color:#203542;max-width:1220px;padding:30px;margin:auto}h1{line-height:1.2}h2{margin-top:32px;color:#17645d}table{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0}th,td{border:1px solid #d0dddf;padding:9px;text-align:left;vertical-align:top}th{background:#e9f3ef}.note{background:#eef6f3;border-left:4px solid #17645d;padding:16px}.muted{color:#526773}a{color:#14645d}@media print{body{font-size:10pt;max-width:none;padding:0}table{font-size:8.5pt}h2{break-after:avoid}tr{break-inside:avoid}}</style><h1>SAMA versions versus the original ground truth</h1>''',
            '<p class="muted">'+esc(evidence['created_at_dubai'])+' · CPU-only analysis of saved predictions. Original JSONL/XLSX files, labels and model weights were not edited. New saved reviewer assessments are excluded.</p>',
            '<div class="note"><b>Finding:</b> On the matched 15-clip category comparison, V3 and V4 tie at 6/15. V4 improves normal recognition but loses one violation-category match. Free-running chat still disagrees with original annotations on both normal clips. There is no demonstrated overall V4 reliability gain.</div>',
            '<h2>1. Matched category comparison: same 15 clips and constrained decoding</h2>',
            table(['Version','Exact category agreement','Violation category matches','Normal category matches','Normal → violation errors','Any violation detected (recall)'],rows),
            '<p>“Any violation detected” checks event presence only; it can be correct while the specific violation category is wrong. V3 marks 10/13 event clips as events; V4 marks 8/13. These 15 development clips have been reused for selection, so these are descriptive annotation-agreement counts, not independent reliability estimates.</p>',
            '<p>V4 gains clip 17.3 (U-turn) and 18.1 (normal highway), but loses 4.16 (stopped obstruction) and 8.21 (phone-distraction category). Phone/tire causes are included exactly as provided in the primary comparison. Excluding those two cause-labeled clips, V3 and V4 each match 4/11 event categories; normal matches remain 1/2 and 2/2.</p>',
            '<h2>2. Every category prediction beside its original label</h2>']
        category_rows=[]
        for change in self.transitions:
            v=change['video_id'];rs={r['version']:r for r in self.categories if key(r['video_id'])==v and r['cohort'] in ['development_15','development_15_v2_protocol']}
            category_rows.append([v,change['reference']+' '+self.names[change['reference']],rs['base']['predicted'],rs['v2']['predicted'] or 'Invalid format',rs['v3']['predicted'],rs['v4']['predicted'],change['change']])
        parts.extend([table(['Video','Original category','Base 8B','V2*','V3','V4','V3 → V4'],category_rows),
            '<p>*V2 used unconstrained output formatting. Its saved run has 1/15 exact valid category matches and 4/15 invalid-format outputs. Its 1/2 normal false-positive count does not make its decoding protocol directly comparable with the forced-ID runs.</p>',
            '<h2>3. Free-running conversation: original violation answer versus model</h2>',
            '<p>The following are the actual third-turn answers from six development conversations. Both models used their own previous generated answers. The final column is an assistant assessment against the text reference, not an expert footage review or an automatic accuracy metric.</p>'])
        judgments={
            '1.4':('Wrong: stopping replaces swerving.','Partial: unsignaled lane change overlaps, but the actor is white instead of orange.'),
            '4.16':('Matches the stopping/collision event.','Wrong: lane change replaces stopped obstruction.'),
            '5.1':('Wrong: stopping replaces shoulder overtaking.','Wrong: shoulder overtaking is missing.'),
            '7.14':('Partial: calls a red traffic light a stop sign.','Wrong: yielding replaces red-light crossing; follow-up says green.'),
            '18.1':('Wrong: invents a stopping/collision event.','Wrong: invents an unsignaled-lane-change violation.'),
            '19.4':('Wrong: does not recognize the normal-driving assessment.','Wrong: invents a red-light violation.')}
        self_rows=[]
        for v,(a,b) in judgments.items():
            rs={r['version']:r for r in self.answers if r['video_id']==v and r['cohort']=='development_15_chat6' and r['turn']==3}
            self_rows.append([v,self.refs[v]['messages'][5]['content'],rs['v3']['prediction'],rs['v4']['prediction'],'V3: '+a+' V4: '+b])
        parts.extend([table(['Video','Original ground truth','V3 answer','V4 answer','Reference-only assessment'],self_rows),
            '<p>Example of a direct contradiction: clip 7.14 has a red signal in the original answer; V4’s fourth answer says green. Clip 19.4’s original describes cars waiting for pedestrians; V4’s third answer claims a red-light violation. Inspect all four turns in the answer viewer.</p>',
            '<p><a href="answer_viewer.html">Open the searchable side-by-side answer viewer</a> · <a href="answer_comparisons.csv">Download all answer comparisons</a></p>',
            '<h2>4. Earlier versions and historical test results</h2>'])
        historic=[]
        for version,m in self.test_metrics.items():historic.append([version.upper(),f"{m['correct']}/14 ({m['agreement']:.1%})",f"{m['normal_false_positives']}/2",'Historical 14-clip test, initially held out at V3 selection'])
        parts.extend([table(['Version','Category agreement','Normal → violation','Scope'],historic),
            '<p>V1 has saved four-turn conversations on a different 17-clip cohort. Its earlier reference-only review found one clear violation-name match and one ambiguous match; this is a qualitative assessment, not the same ID benchmark. All 136 original base/V1 answers and 48 historical base/V3 answers are included in the viewer. V2’s saved 15-clip output is retained above. V5 has not been trained.</p>',
            '<p>The V1, V2 and V3/V4 results differ in source cohorts, prompts or decoding. Do not combine them into one accuracy ranking, and do not treat decreasing validation token loss as equivalent to better factual answers.</p>',
            '<h2>5. Original SAMA-4B versus SAMA-8B descriptions on 171 clips</h2>'])
        caps=[]
        for version,m in self.caption_metrics.items():caps.append([version,m['videos'],f"{m['mean_rouge_l_f1']:.3f}",f"{m['mean_token_f1']:.3f}",m['normalized_exact']])
        parts.extend([table(['Version','Clips','Mean ROUGE-L F1','Mean token-overlap F1','Normalized exact scene matches'],caps),
            f'<p>Both saved scene descriptions are compared with the first answer in your original annotations. {evidence["baseline_caption_matched_inputs"]}/171 pairs share the checked frame indices, generation settings, view, crop, resizing and prompt. These word-overlap values are not semantic accuracy: a generic highway description may share words while missing the actual maneuver. The baseline descriptive prompt also differs from the annotation question, and these all-source captions are a separate task from category-ID classification.</p>',
            '<h2>6. Masks and exact event frames: available references</h2>'])
        masks=[]
        for version,m in self.mask_metrics.items():masks.append(['SAMA-'+version.upper(),f"{m['videos_complete']}/{m['videos_total']}",m['generated_masks'],f"{m['mean_iou_vs_sam3']:.3f}",f"{m['mean_dice_vs_sam3']:.3f}"])
        parts.extend([table(['Version','Completed clips','Mask PNGs','IoU versus SAM3','Dice versus SAM3'],masks),
            '<p>The overlap reference is another model’s pseudo masks, not manually verified pixel masks. Both pipelines used supplied anchor boxes to identify targets. These numbers show agreement with SAM3, not human segmentation accuracy. There is no separate ground-truth mask score for the language-adapted V1–V4 versions. Original annotations provide no structured event start/end/key frames, so exact event-frame accuracy cannot be scored from them.</p>',
            '<h2>7. Reference integrity and reproducibility</h2>',
            f'<p>The original JSONL and XLSX agree on all {self.reference_check["annotation_qa_pairs"]} question/answer pairs across {self.reference_check["annotation_videos"]} annotated video IDs. {self.reference_check["matched_source_videos"]} source clips have saved baseline outputs; 5.14 and 14.11 have no matched source. Penalty answers are preserved in the reference snapshot but are not scored as visual predictions.</p>',
            '<p>Original inputs and predictions are copied under <code>inputs/</code>, with SHA-256 fingerprints in <a href="input_manifest.json">input_manifest.json</a>. No live reviewer edits were used to redefine ground truth. No new inference, GPU work, training, annotation edits or application behavior changes were performed.</p>',
            '<p><a href="comparison.json">Machine-readable results</a> · <a href="category_predictions.csv">Category CSV</a> · <a href="v3_v4_changes.csv">V3/V4 changes</a> · <a href="caption_input_checks.csv">Baseline input checks</a></p></html>'])
        (self.out/'report.html').write_text('\n'.join(parts))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=SDP/'reports/shaheen/groundtruth_comparison_20261201')
    args=parser.parse_args();comparison=Comparison(args.output);comparison.compare();comparison.save()


if __name__=='__main__':main()
