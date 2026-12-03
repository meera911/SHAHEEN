#!/usr/bin/env python3
"""CPU-only: write the V11 design (V10 continued: stronger catalog drill + "no violation" clips) and validate it.

V9 named plausible violations but got the black points wrong for most of them (dev: penalty consistent with
its own stated violation 10/35). V10 keeps V9's supervision (half of each epoch, as replay) and adds, for every
category, the penalty / fine / black points / impoundment / Arabic-name questions, including follow-ups asked
after the penalty was given. Amounts always follow the violation stated earlier in the conversation.

V11 adds the 5 real normal training clips more often and, as extra 'no violation' clips, the part of training
violation clips before the violation starts (>= 3 s, minus a 0.5 s margin, from ViolationTimestamps.xlsx).

Usage: SDP_RUN=v11 v11_design.py
"""
import collections
import json
import os
import sys

if os.environ.get('SDP_RUN') != 'v11':
    raise SystemExit('Run with SDP_RUN=v11 so outputs go to multiturn_8b_v11.')
import v9_common as v9


def main():
    name, init = 'v10', v9.TRAINING / 'SAMA_8B_SHAHEEN_V10/adapter'
    base = json.loads((v9.SDP / 'SDP-sama/multiturn_8b_v10/design.json').read_text())
    design = dict(base, name='SAMA-8B V11 multi-turn violation dialogue: V10 + stronger catalog drill + no-violation clips',
                  seed=20261204, epochs=2, learning_rate=5e-5, warmup_updates=5, replay_fraction=0.5,
                  initialization=dict(name=name, adapter=str(init),
                                      sha256=v9.sha256_file(init / 'adapter_model.safetensors')),
                  catalog_drill=dict(repeats=3, consistent_visual=0.5, full_history=0.5),
                  normal_pre=dict(min_seconds=3.0, margin=0.5, normal_boost=1, penalty_followup=0.5))
    records, cat = v9.videos(), v9.catalog()
    records += v9.pre_violation_records(records, cat, design['normal_pre'])
    to_extract = set()
    by_id = {r['video_id']: r for r in records}
    problems, summary = [], []
    for epoch in range(design['epochs']):
        plan = v9.epoch_plan(design, records, cat, epoch)
        tasks = collections.Counter(e['task'] for e in plan)
        for e in plan:
            r = by_id[e['video_id']]
            if r['split'] != 'train':
                problems.append(f"epoch {epoch}: {e['video_id']} is not a training video")
            if not v9.feature_source(r, e['question']).exists() and r.get('pre_of'):
                to_extract.add((e['video_id'], e['question']))
            elif not v9.feature_source(r, e['question']).exists():
                problems.append(f"epoch {epoch}: no visual tokens for {e['video_id']} / {e['question']}")
            if e['task'] in ('catalog_drill', 'catalog_chain'):
                stated = v9.map_category(e['history'][-1]['content'] if e['task'] == 'catalog_drill'
                                         else e['history'][1]['content'])
                if stated != e['label'] or e['answer'] != v9.catalog_answer(e['question'], cat[e['label']]):
                    problems.append(f"epoch {epoch}: drill answer does not follow the stated violation ({e['label']})")
        drill = [e for e in plan if e['task'].startswith('catalog_')]
        per_class = collections.Counter(e['label'] for e in drill if e['task'] != 'catalog_counterfactual')
        summary.append(dict(epoch=epoch, examples=len(plan), updates=-(-len(plan) // design['accumulation']),
                            tasks=dict(tasks), drill_classes=len(per_class), min_per_class=min(per_class.values())))
    for row in summary:
        print(json.dumps(row))
    pre = [r for r in records if r.get('pre_of')]
    print(f'pre-violation clips: {len(pre)} (frames {min(r["frames"] for r in pre)}-{max(r["frames"] for r in pre)}); '
          f'visual tokens to extract in the features stage: {len(to_extract)}')
    for p in problems[:20]:
        print('PROBLEM', p)
    if problems:
        print(f'\nV10 DESIGN FAILED ({len(problems)} problems).')
        sys.exit(1)
    path = v9.OUT / 'design.json'
    if path.exists() and json.loads(path.read_text()) != design:
        print('\nA different design.json already exists; refusing to overwrite. Remove it deliberately to change the design.')
        sys.exit(1)
    v9.save_json(path, design)
    v9.save_json(v9.OUT / 'prepare_summary.json', dict(plans=summary, init=design['initialization']))
    print('\nOK: design written to', path)


if __name__ == '__main__':
    main()
