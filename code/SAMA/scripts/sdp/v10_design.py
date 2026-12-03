#!/usr/bin/env python3
"""CPU-only: write the V10 design (V9 continued with a catalog drill) and validate its training plan.

V9 named plausible violations but got the black points wrong for most of them (dev: penalty consistent with
its own stated violation 10/35). V10 keeps V9's supervision (half of each epoch, as replay) and adds, for every
category, the penalty / fine / black points / impoundment / Arabic-name questions, including follow-ups asked
after the penalty was given. Amounts always follow the violation stated earlier in the conversation.

Usage: SDP_RUN=v10 v10_design.py [INIT]    INIT = v9 (default) or v9-eN, the V9 adapter to continue from
"""
import collections
import json
import os
import sys

if os.environ.get('SDP_RUN') != 'v10':
    raise SystemExit('Run with SDP_RUN=v10 so outputs go to multiturn_8b_v10.')
import v9_common as v9


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'v9'
    store = v9.TRAINING / 'SAMA_8B_SHAHEEN_V9'
    init = store / 'adapter' if name == 'v9' else store / f"epoch-{name.split('-e')[1]}"
    base = json.loads((v9.SDP / 'SDP-sama/multiturn_8b_v9/design.json').read_text())
    design = dict(base, name='SAMA-8B V10 multi-turn violation dialogue: V9 continued with a full catalog drill',
                  seed=20261203, epochs=2, learning_rate=5e-5, warmup_updates=5, replay_fraction=0.5,
                  initialization=dict(name=name, adapter=str(init),
                                      sha256=v9.sha256_file(init / 'adapter_model.safetensors')),
                  catalog_drill=dict(repeats=2, consistent_visual=0.5, full_history=0.5))
    records, cat = v9.videos(), v9.catalog()
    by_id = {r['video_id']: r for r in records}
    problems, summary = [], []
    for epoch in range(design['epochs']):
        plan = v9.epoch_plan(design, records, cat, epoch)
        tasks = collections.Counter(e['task'] for e in plan)
        for e in plan:
            r = by_id[e['video_id']]
            if r['split'] != 'train':
                problems.append(f"epoch {epoch}: {e['video_id']} is not a training video")
            if not v9.feature_source(r, e['question']).exists():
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
