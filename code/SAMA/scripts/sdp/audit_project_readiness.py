#!/usr/bin/env python3
"""CPU-only review of saved SAMA experiments and the next-training prerequisites."""
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path

SDP=Path(__file__).resolve().parents[3]
OUT=SDP/'reports/shaheen/root_cause_review_20261202'


def read(path):return json.loads(path.read_text())


def rows(path):return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(path):
    sha=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):sha.update(chunk)
    return sha.hexdigest()


def write_review_seed(path,text):
    """A repeated audit must never erase a user's completed review fields."""
    try:
        with path.open('x') as stream:stream.write(text)
    except FileExistsError:return False
    return True


def history_contract(question,history):
    """A context-dependent follow-up cannot silently become standalone training."""
    if not isinstance(question,str) or not question.strip():raise ValueError('Missing question.')
    if not isinstance(history,list) or len(history)%2:raise ValueError('History needs complete question/answer pairs.')
    for index,message in enumerate(history):
        if (message.get('role')!=('user' if index%2==0 else 'assistant')
                or not isinstance(message.get('content'),str) or not message['content'].strip()):
            raise ValueError('History contains an empty turn or invalid role sequence.')
    if question.strip().lower().startswith(('and ','what about ','why did it ','what did it ','which one ','that ')) and not history:
        raise ValueError('Context-dependent follow-up has no conversation history.')


def audit():
    root=SDP/'SDP-sama';v8=root/'multiturn_8b_v8';all_root=root/'all_examples_8b_v8'
    paths=[all_root/'summary.json',all_root/'results.json',v8/'data_summary.json',v8/'train.jsonl',
           v8/'training_design.json',root/'temporal_groundtruth_v1/train.jsonl',Path(__file__),
           SDP/'SAMA/cctvgpt/model_worker.py',SDP/'SAMA/scripts/sdp/finetune_sama_8b.py',
           SDP/'SAMA/scripts/sdp/finetune_8b_v8.py',SDP/'SAMA/scripts/sdp/prepare_8b_v8.py']
    signatures={str(p):digest(p) for p in paths}
    summary=read(all_root/'summary.json');result=read(all_root/'results.json');prepared=read(v8/'data_summary.json')
    training=rows(v8/'train.jsonl');source=rows(root/'temporal_groundtruth_v1/train.jsonl')
    source_by_sha={r['source_video_sha256']:r for r in source}
    counts=Counter(r['class_id'] for r in training);orphans=[]
    for row in training:
        history=(row.get('training_history') or {}).get('messages',[])
        try:history_contract(row['messages'][2]['content'],history)
        except ValueError as exc:orphans.append(dict(video_id=row['video_id'],source_sha256=row['source_video_sha256'],reason=str(exc)))
    models={}
    for variant in ['v6','v8']:
        ps=[p for p in result['predictions'] if p['variant']==variant]
        models[variant]=dict(category_counts=dict(Counter(p['category_prediction'] for p in ps)),
            direct_counts=dict(Counter(p['direct']['category'] or 'UNMAPPED' for p in ps)),
            followup_counts=dict(Counter(p['followup']['category'] or 'UNMAPPED' for p in ps)),
            direct_category_id_agreements=sum(p['direct']['category']==p['category_prediction'] for p in ps),
            direct_unmapped_answers=sum(p['direct']['category'] is None for p in ps),
            per_class=result['per_class']['all_pooled'][variant])
    rare=[dict(category=c,training_sources=n) for c,n in sorted(counts.items()) if n<3]
    evidence=dict(schema='shaheen-project-root-cause-review-v1',client_date='2026-12-02',cuda_used=False,
        saved_experiments_only=True,training_started=False,models_deployed=False,original_annotations_modified=False,
        input_sha256=signatures,category_metrics=summary['metrics'],models=models,
        training=dict(sources=len(training),normal_sources=sum(not r['has_violation'] for r in training),
            class_counts=dict(counts),rare_classes=rare,history_sources=sum(bool(r['training_history']) for r in training),
            first_pass=prepared['first_selection_coverage'],orphan_followup_sources=orphans,
            sources_with_three_identical_type_targets=sum(len({r['messages'][i]['content'] for i in [1,3,5]})==1 for r in training),
            context_flagged_sources=sum(r['context_evidence_required'] for r in training)),
        normal_text_review=summary['normal_answer_text_review'],
        prior_baseline=summary['training_majority_baseline'],
        split_warning=summary['heldout_disclosure'],
        numerics=dict(confirmed_implementation_difference=True,
            training_and_all_example_evaluation='prepare_model_for_kbit_training, input embedding restored to FP16; visual cache extraction without autocast.',
            shaheen_runtime='Direct PeftModel.from_pretrained; category_suggestion visual extraction under FP16 autocast.',
            impact='Precision parity is not established; this is a reproducibility issue, not a proven explanation of the observed collapse.'),
        research_sources=['https://arxiv.org/html/2505.18812v2',
            'https://huggingface.co/docs/peft/en/package_reference/peft_model',
            'https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct'])
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'audit.json').write_text(json.dumps(evidence,indent=2,ensure_ascii=False)+'\n')
    # Prioritize existing TRAINING sources. Holdouts are never silently moved.
    priority=[]
    def add(row,reason):
        if any(x[0]['id']==row['id'] for x in priority):return
        priority.append((row,reason))
    for r in training:
        if not r['has_violation']:add(r,'Verify a genuine normal conversation; only five distinct normal sources exist.')
    for c in sorted(counts,key=lambda c:(counts[c],c)):
        if counts[c]<3:add(next(r for r in training if r['class_id']==c),'Rare category: fewer than three training sources.')
    for c in ['SDP-02','SDP-08']:
        for r in [r for r in training if r['class_id']==c][:2]:
            add(r,'Record whether the assigned cause is visible, report-supplied, or unknown; retain the original label.')
    for c in ['SDP-01','SDP-03','SDP-05','SDP-07','SDP-10','SDP-11']:
        add(next(r for r in training if r['class_id']==c),'Verify visible action, responsible actor/track, and a complete multi-turn conversation.')
    fields=['video_id','split','video','source_sha256','provided_category','provided_category_name','provided_start_seconds',
            'provided_end_seconds','priority_reason','evidence_support','visible_action','source_context_kind','source_context_excerpt',
            'responsible_track_id','scene_answer_reviewed',
            'actor_answer_reviewed','type_answer_reviewed','followup_answer_reviewed','review_status']
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();queue=[]
    for row,reason in priority:
        src=source_by_sha[row['source_video_sha256']]
        record=dict(video_id=row['video_id'],split='train',video=row['video'],source_sha256=row['source_video_sha256'],
            provided_category=row['class_id'],provided_category_name=row['category_name'],
            provided_start_seconds=src['start_seconds'],provided_end_seconds=src['end_seconds'],priority_reason=reason,
            evidence_support='unknown',visible_action='',source_context_kind='',source_context_excerpt='',
            responsible_track_id='',scene_answer_reviewed='',actor_answer_reviewed='',
            type_answer_reviewed='',followup_answer_reviewed='',review_status='pending_visual_review')
        writer.writerow(record)
        queue.append(dict(**record,provided_conversation=src['messages'],provided_fine_qa_excluded_from_model_targets=src['retrieval_qa']))
    write_review_seed(OUT/'priority_review.csv',stream.getvalue())
    write_review_seed(OUT/'priority_review.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in queue))
    readiness=dict(ready_for_production_retraining=False,ready_for_controlled_research_design=True,
        historical_training_artifacts_preserved=True,priority_training_sources=len(queue),
        blockers=['Repair missing follow-up histories and use verified scene/actor/action dialogues.',
            'Resolve visual support versus report-supplied cause labels without overwriting supplied annotations.',
            'Add independent normal footage and support for rare categories; repeated wording does not add independent videos.',
            'Establish native/runtime/cache numerical and prompt parity with a small guarded canary.',
            'Get fresh event/camera-grouped final-test videos; current test and development sets have been consumed.'],
        do_not_repeat=['Unchanged V7 normal oversampling, which missed events.',
            'Unchanged full/half-window voting, crop-only probes, or detector-to-dialogue prompting, which failed previous comparisons.',
            'Training all 171 sources then presenting the same sources as an independent reliability test.'],
        next_experiment='First prove a balanced 4–8 verified TRAINING-video sanity pilot can learn normal and visible actions, with correct versus swapped visual controls and actual generated-history follow-ups. This is a training diagnostic, not an accuracy claim.',
        illustrative_normal_test_size=dict(target_false_positive_rate=.05,one_sided_confidence=.95,
            independent_normal_test_videos=59,allowed_false_positives=0,exact_binomial_upper_bound=1-.05**(1/59),
            note='Illustrative prespecified acceptance target under independent sampling; collect separate calibration/training data and positive-event tests too.'))
    (OUT/'repair_readiness.json').write_text(json.dumps(readiness,indent=2)+'\n')
    if any(digest(Path(p))!=sha for p,sha in signatures.items()):raise ValueError('Audit input changed during read-only review.')
    print(json.dumps(dict(cuda_used=False,history_examples=prepared['first_selection_coverage']['history_examples'],
        orphan_followups=len(orphans),normal_training_sources=5,priority_review_sources=len(queue),output=str(OUT))))


if __name__=='__main__':audit()
