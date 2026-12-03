#!/usr/bin/env python3
"""Prepare task-complete V5 inputs from explicit saved reviewer answers; CPU only."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys

SDP = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(SDP / 'SAMA/cctvgpt'))
from dialogue_review import QUESTIONS, SCHEMA, normalize_answers, review_fingerprint
from training_review import export_dialogues, queue_items
from prepare_reviewed_multiturn import prepare as prepare_visible_reviews, source_index, write_json, write_jsonl
from v5_schedule import schedule, coverage, required_steps

OUT = SDP / 'SDP-sama/multiturn_8b_v5'


def prepare(dialogues, sources, categories):
    examples = {'train': [], 'validation': []}
    excluded = []
    seen = set()
    for row in dialogues:
        digest = row.get('source_video_sha256')
        if digest in seen:
            raise ValueError('A source has duplicate dialogue reviews.')
        seen.add(digest)
        if row.get('annotation_source') != 'saved_reviewer_dialogue' or row.get('dialogue_schema') != SCHEMA:
            raise ValueError('Only explicit saved reviewer dialogue is accepted.')
        if row.get('visual_only_training_eligible') is not True or not row.get('reviews'):
            raise ValueError('A complete visible-evidence source review is required.')
        if not row.get('reviewed_at') or type(row.get('reviewed_by_user_id')) is not int:
            raise ValueError('Reviewer identity and saved review time are required.')
        source = sources.get(digest)
        if not source or row.get('split') != source['split'] or source['split'] not in examples:
            raise ValueError('Dialogue is outside its fixed training/validation source.')
        if Path(row['video']).resolve() != Path(source['video']).resolve():
            raise ValueError('Dialogue source path changed.')
        messages = row.get('messages')
        if not isinstance(messages, list) or len(messages) != 8:
            raise ValueError('Four complete deployed question/answer turns are required.')
        for turn, (_, question) in enumerate(QUESTIONS):
            if (messages[2*turn] != dict(role='user', content=question)
                    or messages[2*turn+1].get('role') != 'assistant'):
                raise ValueError('Dialogue questions differ from the V5 task definition.')
        answers = normalize_answers(dict(confirmed_visible=True, answers={
            key: messages[2*turn+1].get('content') for turn, (key, _) in enumerate(QUESTIONS)}))
        for review in row['reviews']:
            if (review.get('source_video_sha256') != digest or review.get('split') != row['split']
                    or review.get('analysis_id') != row.get('analysis_id')):
                raise ValueError('A source review was attached to another dialogue.')
        verified, context_required = prepare_visible_reviews(row['reviews'], sources, categories)
        if context_required:
            excluded.extend(dict(item, dialogue_excluded=True) for item in context_required)
            continue
        if len(verified[source['split']]) != 1:
            raise ValueError('Expected exactly one reviewed source.')
        visible = verified[source['split']][0]
        if row.get('class_ids') != visible['class_ids']:
            raise ValueError('Dialogue categories disagree with the reviewed source.')
        events = [dict(class_id=r['class_id'], explanation=r.get('explanation'),
                       start_frame=r['start_frame'], end_frame=r['end_frame'], key_frame=r['key_frame'],
                       object_id=r['track_id'], evidence_basis=r.get('evidence_basis'),
                       source_reference=r.get('source_reference'))
                  for r in row['reviews'] if r['kind'] == 'event']
        expected = review_fingerprint(row, events)
        if row.get('review_sha256') != expected:
            raise ValueError('Dialogue is stale or its supporting review changed.')
        if row['finding'] != ('potential' if events else 'none'):
            raise ValueError('Dialogue finding disagrees with reviewed events.')
        natural = [message for key, question in QUESTIONS for message in
                   (dict(role='user', content=question), dict(role='assistant', content=answers[key]))]
        natural[0]['content'] = '<video>\n' + natural[0]['content']
        examples[source['split']].append(dict(
            id='v5_' + digest[:16], video_id=source['video_id'], video=source['video'], split=source['split'],
            source_video_sha256=digest, frame_count=source['frame_count'], fps=source['fps'],
            messages=natural, class_ids=visible['class_ids'], class_id=visible['class_ids'][0],
            category_training_eligible=len(visible['class_ids']) == 1,
            annotation_source='saved_reviewer_dialogue', dialogue_schema=SCHEMA,
            reviewed_at=row['reviewed_at'], reviewed_by_user_id=row['reviewed_by_user_id'],
            review_sha256=row['review_sha256'], source_hash_verified_at_preparation=True,
            evidence_basis='visible', temporal_targets=visible['temporal_targets'],
            temporal_localization_training_ready=False,
            reference_assistant_answers_used=False))
    return examples, excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database', type=Path, default=SDP / 'SAMA/cctvgpt/var/cctvgpt.sqlite3')
    parser.add_argument('--user-id', type=int, default=1)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--steps', type=int, default=96)
    parser.add_argument('--require-ready', action='store_true')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('Use a positive update budget.')
    if (args.output / 'train_result.json').exists():
        raise ValueError('An experiment already trained here. Prepare a new version instead.')
    with sqlite3.connect('file:' + str(args.database.resolve()) + '?mode=ro', uri=True) as connection:
        connection.row_factory = sqlite3.Row
        categories = {r['id']: r['name_en'] for r in connection.execute('SELECT id,name_en FROM rules')}
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='dialogue_reviews'").fetchone():
            raise ValueError('Start the updated SHAHEEN service to initialize dialogue reviews first.')
        dialogues = export_dialogues(connection, args.user_id)
        queue = queue_items(connection, args.user_id)
    examples, excluded = prepare(dialogues, source_index(), categories)
    classification = [r for r in examples['train'] if r['category_training_eligible']]
    reasons = []
    for split in examples:
        if not examples[split]:reasons.append('No complete reviewed four-turn sources in ' + split + '.')
        for normal in (False, True):
            if not any((all(int(c[-2:]) >= 18 for c in r['class_ids'])) == normal for r in examples[split]):
                reasons.append(split + ' needs ' + ('normal' if normal else 'visible-event') + ' reviewed examples.')
    if not classification:reasons.append('No single-category reviewed training examples.')
    minimum = required_steps(classification, examples['train'], range(4), 1)
    first_evaluation = max(32, math.ceil(minimum / 32) * 32)
    if first_evaluation > args.steps:
        reasons.append(f'The {args.steps}-update budget cannot cover all tasks before selection at {first_evaluation}.')
    args.output.mkdir(parents=True, exist_ok=True)
    for split in examples:write_jsonl(args.output / (split + '.jsonl'), examples[split])
    write_jsonl(args.output / 'context_required.jsonl', excluded)
    checklist = []
    for item in queue:
        priority = ('1_existing_normal' if item['split'] == 'train' and int(item['reference_category_id'][-2:]) >= 18
                    else '2_observable_event' if item['reference_category_id'] not in {'SDP-02', 'SDP-08'}
                    else '3_cause_support_required')
        checklist.append(dict(item, priority=priority,
            review_url='http://127.0.0.1:8787/#/analysis/' + item['analysis_id'],
            workflow_url='http://127.0.0.1:8787/#/training-review?dialogue=pending',
            required_answer_fields=[key for key, _ in QUESTIONS]))
    checklist.sort(key=lambda row: (row['priority'], row['split'] != 'train', row['video_id']))
    write_json(args.output / 'review_checklist.json', checklist)
    planned = []
    if not reasons:
        planned = schedule(classification, examples['train'], args.steps, turns=range(4), classification_slots=1)
        first = coverage(planned, first_evaluation, classification, examples['train'], range(4))
        if not first['complete']:raise ValueError('First-selection task coverage failed.')
        write_jsonl(args.output / 'planned_schedule.jsonl', [dict(id=r['id'], turn=t) for r,t in planned])
    else:
        first = None
        (args.output / 'planned_schedule.jsonl').unlink(missing_ok=True)
    summary = dict(schema='sama-8b-v5-reviewed-task-complete', base_model='SAMA-8B',
        train_sources=len(examples['train']), validation_sources=len(examples['validation']),
        reviewed_dialogues_read=len(dialogues), excluded_sources=len(excluded),
        dataset_prepared=not reasons, readiness_reasons=reasons,
        state='prepared_for_short_pilot_only' if not reasons else 'waiting_for_reviewed_dialogue',
        deployed_natural_turns=4, category_slots_per_update=1, natural_slots_per_update=3,
        planned_optimizer_steps=args.steps, first_evaluation_step=first_evaluation,
        first_selection_coverage=first, training_started=False,
        requires_new_question_conditioned_visual_cache=True,
        generated_history_training_available=False,
        reference_answers_in_evaluation=False, old_test_used=False,
        automatic_event_timing_trained=False, production_approved=False,
        source_fingerprints={split:hashlib.sha256((args.output/(split+'.jsonl')).read_bytes()).hexdigest() for split in examples},
        review_queue='http://127.0.0.1:8787/#/training-review?dialogue=pending',
        queued_sources=len(queue), saved_dialogue_sources=sum(r['dialogue_state']=='ready' for r in queue))
    write_json(args.output / 'data_summary.json', summary)
    print(json.dumps(summary, indent=2))
    if args.require_ready and reasons:raise SystemExit(2)


if __name__ == '__main__':
    main()
