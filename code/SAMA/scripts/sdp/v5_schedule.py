"""Explicit source/question coverage for new SAMA experiments; no ML imports."""
import collections
import math
import random


def _round(items, rng, family):
    groups = collections.defaultdict(list)
    for item in items:
        groups[family(item)].append(item)
    for values in groups.values():
        rng.shuffle(values)
    keys = list(sorted(groups)); rng.shuffle(keys)
    while any(groups.values()):
        for key in keys:
            if groups[key]:
                yield groups[key].pop()


def required_steps(classification, natural, turns=(0, 1), classification_slots=3):
    if classification_slots not in (1, 2, 3):
        raise ValueError('Use one, two or three classification slots per update.')
    return max(math.ceil(len(classification) / classification_slots),
               math.ceil(len(natural) * len(turns) / (4 - classification_slots)))


def schedule(classification, natural, steps, turns=(0, 1), classification_slots=3, seed=20261201, question_count=4):
    """Cover each source/task before repeating; interleave normal/event families.

    Three classification slots retain the v4 control mixture. For task-complete
    reviewed V5 data use one classification slot and three natural slots.
    """
    if not classification or not natural or not turns or len(set(turns)) != len(turns):
        raise ValueError('Unique question turns and nonempty supervision pools are required.')
    if type(question_count) is not int or question_count < 1:
        raise ValueError('A positive question count is required.')
    if any(type(turn) is not int or turn not in range(question_count) for turn in turns):
        raise ValueError('Natural turns must index the available questions.')
    for pool in (classification, natural):
        if len({row['id'] for row in pool}) != len(pool):
            raise ValueError('A source occurs twice in a supervision pool.')
    minimum = required_steps(classification, natural, turns, classification_slots)
    if type(steps) is not int or steps < minimum:
        raise ValueError(f'At least {minimum} updates are required for complete task coverage.')
    rng = random.Random(seed)
    def family(row):
        return int(row['class_id'][-2:]) >= 18
    def cycle(items, key):
        while True:
            yield from _round(items, rng, key)
    categories = cycle(list(classification), family)
    pairs = cycle([(row, turn) for row in natural for turn in turns], lambda pair: family(pair[0]))
    result = []
    for _ in range(steps):
        result.extend((next(categories), -1) for _ in range(classification_slots))
        result.extend(next(pairs) for _ in range(4 - classification_slots))
    return result


def coverage(plan, steps, classification, natural, turns=(0, 1)):
    exposed = plan[:steps * 4]
    expected = {(row['id'], turn) for row in natural for turn in turns}
    seen = collections.Counter((row['id'], turn) for row, turn in exposed if turn >= 0)
    categories = {row['id'] for row, turn in exposed if turn == -1}
    missing_categories = sorted({row['id'] for row in classification} - categories)
    missing_pairs = sorted(expected - set(seen))
    return dict(optimizer_steps=steps, supervised_examples=len(exposed),
                category_sources_seen=len(categories), category_sources_available=len(classification),
                natural_pairs_seen=len(set(seen) & expected), natural_pairs_available=len(expected),
                missing_category_sources=missing_categories,
                missing_natural_pairs=[dict(id=name, turn=turn) for name, turn in missing_pairs],
                natural_examples_by_turn=dict(sorted(collections.Counter(t for _, t in exposed if t >= 0).items())),
                complete=not missing_categories and not missing_pairs)
