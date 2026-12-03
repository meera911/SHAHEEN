#!/usr/bin/env python3
"""Score V9 evaluation conversations against the supplied ground truth (CPU only).

Usage: v9_score.py dev|test [NAME ...]   (default: every eval/*.SPLIT.json)
Writes multiturn_8b_v9/score_SPLIT.json and prints a comparison table.
"""
import collections
import json
import math
import sys

import v9_common as v9


def wilson(k, n, z=1.96):
    if not n:
        return [0.0, 0.0]
    p = k / n
    centre, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((centre - half) / (1 + z * z / n), 3), round((centre + half) / (1 + z * z / n), 3)]


def expected_amounts(entry):
    return dict(fine=0, points=0) if entry is None or entry['normal'] else dict(fine=entry['fine'], points=entry['points'] or 0)


def score(run, cat):
    rows, totals = [], collections.Counter()
    per_class = collections.defaultdict(lambda: collections.Counter())
    for vid, item in sorted(run['videos'].items(), key=lambda kv: [int(p) for p in kv[0].split('.')]):
        truth = item['class_id']
        normal = cat[truth]['normal']
        turns = {t['question']: t['answer'] for t in item['turns']}
        stated = v9.map_category(turns[v9.VIOLATION])
        direct = v9.map_category(item['direct'])
        stated_entry = cat.get(stated)
        penalty, points = v9.amounts(turns[v9.PENALTY]), v9.amounts(turns[v9.POINTS])
        truth_amounts, stated_amounts = expected_amounts(cat[truth]), expected_amounts(stated_entry)
        row = dict(
            video_id=vid, truth=truth, normal=normal, category_id=item['category_id'], stated=stated, direct=direct,
            dialogue_exact=stated == truth, direct_exact=direct == truth, id_exact=item['category_id'] == truth,
            dialogue_level=stated is not None and cat[stated]['normal'] == normal,
            false_accusation=normal and stated is not None and not cat[stated]['normal'],
            direct_false_accusation=normal and direct is not None and not cat[direct]['normal'],
            missed_violation=not normal and stated is not None and cat[stated]['normal'],
            unmapped=stated is None,
            penalty_correct=penalty['fine'] == truth_amounts['fine'] and penalty['points'] in (None, truth_amounts['points']),
            penalty_consistent=stated is not None and penalty['fine'] == stated_amounts['fine']
            and penalty['points'] in (None, stated_amounts['points']),
            points_correct=points['points'] == truth_amounts['points'],
            points_consistent=stated is not None and points['points'] == stated_amounts['points'],
            answers=dict(violation=turns[v9.VIOLATION], direct=item['direct'], penalty=turns[v9.PENALTY],
                         points=turns[v9.POINTS], scene=turns[v9.SCENE]),
        )
        rows.append(row)
        for key in ('dialogue_exact', 'direct_exact', 'id_exact', 'dialogue_level', 'false_accusation',
                    'direct_false_accusation', 'missed_violation', 'unmapped', 'penalty_correct', 'penalty_consistent',
                    'points_correct', 'points_consistent'):
            totals[key] += bool(row[key])
        totals['videos'] += 1
        totals['normal_videos'] += normal
        per_class[truth]['videos'] += 1
        per_class[truth]['dialogue_exact'] += row['dialogue_exact']
        per_class[truth]['id_exact'] += row['id_exact']
    n = totals['videos']
    metrics = dict(
        videos=n, normal_videos=totals['normal_videos'],
        violation_in_dialogue=f"{totals['dialogue_exact']}/{n}", violation_in_dialogue_ci95=wilson(totals['dialogue_exact'], n),
        violation_direct=f"{totals['direct_exact']}/{n}", category_id=f"{totals['id_exact']}/{n}",
        violation_vs_normal_correct=f"{totals['dialogue_level']}/{n}",
        normal_falsely_accused=f"{totals['false_accusation']}/{totals['normal_videos']}",
        normal_falsely_accused_direct=f"{totals['direct_false_accusation']}/{totals['normal_videos']}",
        violations_called_normal=f"{totals['missed_violation']}/{n - totals['normal_videos']}",
        unmapped_violation_answers=totals['unmapped'],
        penalty_correct=f"{totals['penalty_correct']}/{n}", penalty_consistent_with_own_answer=f"{totals['penalty_consistent']}/{n}",
        points_correct=f"{totals['points_correct']}/{n}", points_consistent_with_own_answer=f"{totals['points_consistent']}/{n}",
        stated_category_counts=dict(collections.Counter(r['stated'] or 'unmapped' for r in rows).most_common()),
    )
    return metrics, rows, {k: dict(v) for k, v in sorted(per_class.items())}


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else 'dev'
    names = sys.argv[2:] or sorted(p.name.split('.')[0] for p in (v9.OUT / 'eval').glob(f'*.{split}.json'))
    cat = v9.catalog()
    report = {}
    for name in names:
        run = json.loads((v9.OUT / 'eval' / f'{name}.{split}.json').read_text())
        metrics, rows, per_class = score(run, cat)
        report[name] = dict(metrics=metrics, per_class=per_class, rows=rows, adapter_sha256=run['adapter_sha256'])
    v9.save_json(v9.OUT / f'score_{split}.json', report)
    keys = ['videos', 'violation_in_dialogue', 'violation_direct', 'category_id', 'violation_vs_normal_correct',
            'normal_falsely_accused', 'normal_falsely_accused_direct', 'violations_called_normal', 'unmapped_violation_answers',
            'penalty_correct', 'penalty_consistent_with_own_answer', 'points_correct', 'points_consistent_with_own_answer']
    width = max(map(len, keys))
    print(f"{'metric':<{width}}  " + '  '.join(f'{n:>10}' for n in names))
    for key in keys:
        print(f'{key:<{width}}  ' + '  '.join(f"{str(report[n]['metrics'][key]):>10}" for n in names))
    for name in names:
        print(f"\n{name} stated categories: {report[name]['metrics']['stated_category_counts']}")


if __name__ == '__main__':
    main()
