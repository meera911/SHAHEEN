"""Shared data, catalog, feature and scoring helpers for SAMA-8B V9.

V9 trains SAMA-8B to hold the user's multi-turn violation conversation (scene, actor,
violation, detail, penalty) on all training videos, with category-balanced sampling,
history-swap examples and catalog questions (fine, black points, impoundment, Arabic name).
Visual tokens are the frozen native SAMA recipe used by SHAHEEN; only the language LoRA trains.
"""
import collections
import hashlib
import io
import json
import os
import pickle
import random
import re
import time
import zipfile
from pathlib import Path

SDP = Path('/home/basit/Downloads/SDP')
TRAINING = Path('/media/basit/Backup Plus/SDP-training')
RUN = os.environ.get('SDP_RUN', 'v9')  # v9 by default; later runs (v10, ...) get their own outputs and adapters
if not re.fullmatch(r'v\d+', RUN):
    raise SystemExit('SDP_RUN must look like v10.')
OUT = SDP / f'SDP-sama/multiturn_8b_{RUN}'
STORE = TRAINING / f'SAMA_8B_SHAHEEN_{RUN.upper()}'
FEATURES = TRAINING / 'SAMA_8B_SHAHEEN_V9/features'  # visual tokens (same recipe) are shared by every run
MODEL = SDP / '.checkpoints/SAMA_8B'
V3_FEATURES = Path('/media/basit/Backup Plus/SDP-training/SAMA_8B_SHAHEEN/features')
GROUND = SDP / 'SDP-sama/temporal_groundtruth_v1'
V3_ROWS = SDP / 'SDP-sama/multiturn_8b'
ANNOTATIONS = SDP / 'Annotations/SAMA_MultiTurn_Annotations-2.jsonl'
CATALOG_XLSX = SDP / 'Annotations/Violations.xlsx'
TIMESTAMPS_XLSX = SDP / 'Annotations/ViolationTimestamps.xlsx'
V6_ADAPTER = Path('/media/basit/Backup Plus/SDP-training/SAMA_8B_SHAHEEN_V6/adapter')
REPAIR_ADAPTER = Path('/media/basit/Backup Plus/SDP-training/SAMA_8B_REVIEWED_HISTORY_REPAIR_V1/adapter')
RECIPE = 'native-question-conditioned-visual-tokens-v1-32frames-dense5'
LORA_TARGETS = ['wqkv', 'wo', 'w1', 'w2', 'w3']
SPLITS = ('train', 'validation', 'development', 'test')

SCENE = 'What happens in this video?'
ACTOR = 'Which vehicle or road user is involved in that behavior?'
VIOLATION = 'Which traffic violation, if any, occurs?'
PENALTY = 'What is the penalty for this violation?'
PENALTY_NEUTRAL = 'Is there a penalty for this behavior?'
FINE = 'What is its fine?'
POINTS = 'How many black points does it carry?'
IMPOUND = 'Is the vehicle impounded?'
ARABIC = 'What is this violation called in Arabic?'
CATALOG_QUESTIONS = [PENALTY, PENALTY_NEUTRAL, FINE, POINTS, IMPOUND, ARABIC]
CATALOG_WEIGHTS = [.30, .20, .15, .15, .10, .10]
# Evaluation never uses the video-specific fourth question: it can reveal the category.
EVAL_TURNS = [SCENE, ACTOR, VIOLATION, PENALTY, POINTS]


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def progress(stage, **values):
    record = dict(stage=stage, updated_at=time.time(), **values)
    save_json(OUT / 'progress.json', record)
    with (OUT / 'history.jsonl').open('a') as log:
        log.write(json.dumps(record, ensure_ascii=False) + '\n')


# ---------------------------------------------------------------- catalog
def catalog():
    import openpyxl
    sheet = openpyxl.load_workbook(CATALOG_XLSX, read_only=True, data_only=True).worksheets[0]
    rows = list(sheet.iter_rows(values_only=True))[1:21]

    def text(value):
        return 'None' if value is None else str(value).replace('​', '').replace('\xa0', ' ').strip()

    def number(value):
        found = re.search(r'\d[\d,]*', value)
        return int(found.group().replace(',', '')) if found else None

    result = {}
    for index, row in enumerate(rows, 1):
        name_en, name_ar, fine, points, impound = (text(v) for v in row[:5])
        key = f'SDP-{index:02d}'
        result[key] = dict(class_id=key, name_en=name_en, name_ar=name_ar, fine=number(fine), points=number(points),
                           impoundment=None if impound.lower() == 'none' else impound, normal=index >= 18)
    if len(result) != 20 or any(c['fine'] is None for c in result.values() if not c['normal']):
        raise ValueError('Violations.xlsx must list 17 violations with fines and 3 normal categories.')
    return result


def penalty_phrase(entry):
    points = f"{entry['points']} black points" if entry['points'] else 'no black points'
    impound = f"vehicle impoundment for {entry['impoundment']}" if entry['impoundment'] else 'no vehicle impoundment'
    return f"a fine of AED {entry['fine']:,}, {points}, and {impound}"


def catalog_answer(question, entry):
    """Reference answer to a catalog question, given the violation stated in the conversation."""
    if entry['normal']:
        return {
            PENALTY: 'No traffic violation occurs, so no fine, black points, or vehicle impoundment applies.',
            PENALTY_NEUTRAL: 'No. This is normal driving behavior, so no fine, black points, or vehicle impoundment applies.',
            FINE: 'There is no fine because no traffic violation occurs.',
            POINTS: 'None. No traffic violation occurs, so no black points apply.',
            IMPOUND: 'No. No traffic violation occurs, so the vehicle is not impounded.',
            ARABIC: f"No violation occurs. In Arabic, this behavior is called {entry['name_ar']}.",
        }[question]
    return {
        PENALTY: f'The penalty is {penalty_phrase(entry)}.',
        PENALTY_NEUTRAL: f'Yes. The penalty is {penalty_phrase(entry)}.',
        FINE: f"The fine is AED {entry['fine']:,}.",
        POINTS: f"It carries {entry['points']} black points." if entry['points'] else 'It carries no black points.',
        IMPOUND: (f"Yes. The vehicle is impounded for {entry['impoundment']}." if entry['impoundment']
                  else 'No. There is no vehicle impoundment for this violation.'),
        ARABIC: f"In Arabic, it is called {entry['name_ar']}.",
    }[question]


# ---------------------------------------------------------------- videos
def videos():
    """All available videos: fixed split, supplied category, source and the supplied 5-turn conversation."""
    supplied = {r['video_id'].replace(' ', ''): r for r in jsonl(ANNOTATIONS)}
    v3 = {r['video_id'].replace(' ', ''): r for s in SPLITS for r in jsonl(V3_ROWS / f'{s}.jsonl')}
    result = []
    for split in SPLITS:
        for row in jsonl(GROUND / f'{split}.jsonl'):
            if not row.get('video_available'):
                continue
            vid = row['video_id'].replace(' ', '')
            conversation = [dict(role=m['role'], content=m['content'].replace('<video>\n', '').strip())
                            for m in supplied[vid]['messages']]
            result.append(dict(video_id=vid, split=split, class_id=row['class_id'], video=row['video'],
                               sha=row['source_video_sha256'], frames=row['frame_count'], fps=row['fps'],
                               conversation=conversation, v3_id=v3[vid]['id']))
    return result


def canonical_violation_answers(records):
    """Most common supplied answer to the violation question for each category."""
    answers = collections.defaultdict(collections.Counter)
    for r in records:
        if not r.get('pre_of'):
            answers[r['class_id']][r['conversation'][5]['content']] += 1
    return {k: v.most_common(1)[0][0] for k, v in answers.items()}


# ---------------------------------------------------------------- visual features
def question_key(question):
    return hashlib.sha256(question.encode()).hexdigest()[:16]


def v3_feature_path(record, turn):
    return V3_FEATURES / f"{record['v3_id']}.turn{turn}.pt"


def v9_feature_path(record, question):
    tag = f".pre{record['frames']}" if record.get('pre_of') else ''  # pre-violation segment of the clip
    return FEATURES / f"{record['sha']}{tag}.{question_key(question)}.pt"


def feature_source(record, question):
    """V3 cache for the four supplied conversation turns; V9 cache for every other question."""
    for turn in range(0 if record.get('pre_of') else 4):
        if record['conversation'][2 * turn]['content'] == question:
            return v3_feature_path(record, turn)
    return v9_feature_path(record, question)


NORMAL_PRE_ANSWER = 'No traffic violation occurs. The vehicles show normal driving.'
NORMAL_PRE_QUESTIONS = [VIOLATION, PENALTY, PENALTY_NEUTRAL]


def violation_starts():
    """Supplied start time (s) of the violation in each clip (Annotations/ViolationTimestamps.xlsx)."""
    import openpyxl
    sheet = openpyxl.load_workbook(TIMESTAMPS_XLSX, read_only=True, data_only=True).worksheets[0]
    starts = {}
    for row in list(sheet.iter_rows(values_only=True))[1:]:
        match = re.search(r'\d+(\.\d+)?', str(row[1] or '')) if row and row[0] is not None else None
        if match:
            starts[re.sub(r'\s', '', str(row[0]))] = float(match.group())
    return starts


def pre_violation_records(records, cat, config):
    """Training-only 'no violation' clips: the part of a training violation clip before the violation starts."""
    starts, out = violation_starts(), []
    for r in records:
        start = starts.get(r['video_id'])
        if (r['split'] != 'train' or r.get('pre_of') or cat[r['class_id']]['normal'] or start is None
                or start < config['min_seconds']):
            continue
        frames = int((start - config['margin']) * r['fps'])
        if frames >= 16:  # class_id is deliberately not a catalog key: these records never enter category draws
            out.append(dict(r, video_id=r['video_id'] + 'p', pre_of=r['video_id'], class_id='NORMAL-PRE',
                            frames=frames, conversation=None))
    return out


def feature_metadata(path):
    """Read the non-tensor fields of a torch .pt file without loading its tensors."""
    class Reader(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith('torch'):
                if name == '_rebuild_tensor_v2':
                    return lambda storage, offset, size, stride, *rest: ('tensor', tuple(size))
                return lambda *args, **kwargs: None
            if module == 'collections' and name == 'OrderedDict':
                return collections.OrderedDict
            raise pickle.UnpicklingError(f'Unexpected class {module}.{name}')

        def persistent_load(self, pid):
            return None

    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.endswith('data.pkl'))
        value = Reader(io.BytesIO(archive.read(name))).load()
    return {k: v for k, v in value.items() if isinstance(v, (str, int, float, tuple))}


def check_feature(meta, record, question):
    shape = meta.get('visual')
    return (meta.get('question') == question and meta.get('source_sha256') == record['sha']
            and meta.get('recipe') == RECIPE and isinstance(shape, tuple) and shape[0] == 'tensor'
            and shape[1][1] == 4096 and 1280 < shape[1][0] <= 1312)


def load_visual(record, question):
    import torch
    path = feature_source(record, question)
    value = torch.load(path, map_location='cpu', weights_only=True)
    visual = value['visual']
    if (value.get('question') != question or value.get('source_sha256') != record['sha']
            or value.get('recipe') != RECIPE or visual.dtype != torch.float16 or visual.shape[1] != 4096
            or not 1280 < visual.shape[0] <= 1312 or not torch.isfinite(visual).all()):
        raise ValueError(f'Feature cache mismatch: {path}')
    return visual


def save_feature(path, visual, question, source_sha):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial')
    torch.save(dict(visual=visual.detach().to('cpu', dtype=torch.float16).contiguous(), question=question,
                    source_sha256=source_sha, recipe=RECIPE), temporary)
    temporary.replace(path)


# ---------------------------------------------------------------- training plan
def turn(record, index):
    c = record['conversation']
    return c[2 * index]['content'], c[2 * index + 1]['content']


def history(record, turns):
    out = []
    for index in range(turns):
        q, a = turn(record, index)
        out += [dict(role='user', content=q), dict(role='assistant', content=a)]
    return out


def epoch_plan(design, records, cat, epoch):
    """Deterministic, category-balanced list of supervised examples for one epoch."""
    rng = random.Random(design['seed'] * 1000 + epoch)
    train = [r for r in records if r['split'] == 'train' and not r.get('pre_of')]
    by_class = collections.defaultdict(list)
    for r in train:
        by_class[r['class_id']].append(r)
    classes = sorted(by_class)
    weights = {c: len(by_class[c]) ** design['balance_power'] for c in classes}
    # Fixed per-class quotas (largest remainder), so even single-video classes appear every epoch.
    expected = {c: len(train) * weights[c] / sum(weights.values()) for c in classes}
    quota = {c: int(expected[c]) for c in classes}
    for c in sorted(classes, key=lambda c: (expected[c] - quota[c], rng.random()), reverse=True)[:len(train) - sum(quota.values())]:
        quota[c] += 1
    draws = []
    for c in classes:
        pool = []
        while len(pool) < quota[c]:
            pool += rng.sample(by_class[c], len(by_class[c]))
        draws += pool[:quota[c]]
    canon = canonical_violation_answers(records)
    p = design['probabilities']
    plan = []
    for r in draws:
        cls = r['class_id']
        vid = r['video_id']
        add = lambda task, q, a, h, label=None: plan.append(
            dict(task=task, video_id=vid, question=q, answer=a, history=h, **({'label': label} if label else {})))
        add('category_id', VIOLATION, cls, [])
        q3, a3 = turn(r, 2)
        add('violation', q3, a3, history(r, 2) if rng.random() < p['violation_in_dialogue'] else [])
        if rng.random() < p['history_swap']:
            donor = rng.choice([x for x in train if x['class_id'] != cls])
            add('history_swap', q3, a3, history(donor, 2), label=donor['video_id'])
        if rng.random() < p['scene']:
            add('scene', *turn(r, 0), [])
        if rng.random() < p['actor']:
            add('actor', *turn(r, 1), history(r, 1))
        if rng.random() < p['detail']:
            add('detail', *turn(r, 3), history(r, 3))
        question = rng.choices(CATALOG_QUESTIONS, CATALOG_WEIGHTS)[0]
        if rng.random() < p['catalog_counterfactual']:
            stated = rng.choice([c for c in cat if c != cls])
            add('catalog_counterfactual', question, catalog_answer(question, cat[stated]),
                [dict(role='user', content=VIOLATION), dict(role='assistant', content=canon[stated])], label=stated)
        else:
            own_question, own_answer = turn(r, 4)
            answer = own_answer if question == own_question else catalog_answer(question, cat[cls])
            add('catalog', question, answer, history(r, 3))
    if design.get('replay_fraction', 1) < 1:
        plan = rng.sample(plan, round(len(plan) * design['replay_fraction']))
    if design.get('catalog_drill'):
        plan += catalog_drill(design['catalog_drill'], by_class, train, cat, canon, rng)
    if design.get('normal_pre'):
        plan += normal_examples(design['normal_pre'], records, train, cat, rng)
    rng.shuffle(plan)
    return plan


def normal_examples(config, records, train, cat, rng):
    """'No violation' supervision: real normal clips (boosted) and pre-violation segments of violation clips."""
    plan = []
    for r in [x for x in train if cat[x['class_id']]['normal']]:
        for _ in range(config['normal_boost']):
            q3, a3 = turn(r, 2)
            plan.append(dict(task='normal_boost', video_id=r['video_id'], question=q3, answer=a3,
                             history=history(r, 2) if rng.random() < .5 else []))
    stated = [dict(role='user', content=VIOLATION), dict(role='assistant', content=NORMAL_PRE_ANSWER)]
    for r in [x for x in records if x.get('pre_of')]:
        plan.append(dict(task='normal_pre', video_id=r['video_id'], question=VIOLATION, answer=NORMAL_PRE_ANSWER, history=[]))
        if rng.random() < config['penalty_followup']:
            q = rng.choice([PENALTY, PENALTY_NEUTRAL])  # normal answers are identical for every normal category
            plan.append(dict(task='normal_pre_penalty', video_id=r['video_id'], question=q,
                             answer=catalog_answer(q, cat['SDP-18']), history=stated))
    return plan


DRILL_QUESTIONS = [PENALTY, FINE, POINTS, IMPOUND, ARABIC]
NORMAL_DRILL_QUESTIONS = [PENALTY, PENALTY_NEUTRAL, POINTS]


def catalog_drill(config, by_class, train, cat, canon, rng):
    """Catalog Q&A for every category; the answer follows the violation stated earlier in the conversation."""
    plan = []
    stated = lambda c: [dict(role='user', content=VIOLATION), dict(role='assistant', content=canon[c])]
    for c in sorted(cat):
        entry = cat[c]
        for _ in range(config['repeats']):
            for q in NORMAL_DRILL_QUESTIONS if entry['normal'] else DRILL_QUESTIONS:
                if by_class.get(c) and rng.random() < config['consistent_visual']:
                    r = rng.choice(by_class[c])
                    h = history(r, 3) if rng.random() < config['full_history'] else stated(c)
                else:  # the video may show something else: the amounts must follow the stated violation
                    r, h = rng.choice(train), stated(c)
                plan.append(dict(task='catalog_drill', video_id=r['video_id'], question=q,
                                 answer=catalog_answer(q, entry), history=h, label=c))
            if not entry['normal']:  # follow-up questions after the penalty was already given
                r = rng.choice(by_class[c]) if by_class.get(c) and rng.random() < config['consistent_visual'] else rng.choice(train)
                h = stated(c) + [dict(role='user', content=PENALTY), dict(role='assistant', content=catalog_answer(PENALTY, entry))]
                for q in (POINTS, rng.choice([FINE, IMPOUND, ARABIC])):
                    plan.append(dict(task='catalog_chain', video_id=r['video_id'], question=q,
                                     answer=catalog_answer(q, entry), history=h, label=c))
    return plan


# ---------------------------------------------------------------- scoring
CATEGORY_PATTERNS = [
    ('SDP-05', r'hard shoulder|from the shoulder|on the shoulder|shoulder lane'),
    ('SDP-09', r'\btoll\b|\bdarb\b'),
    ('SDP-07', r'red (light|signal|traffic)|traffic light|bypass\w* the (light|signal)|(jump|run)\w* the (light|signal)'),
    ('SDP-03', r'pedestrian'),
    ('SDP-15', r'emergency'),
    ('SDP-14', r'waste|litter|garbage|trash|rubbish|thrown|throw'),
    ('SDP-13', r'minor accident|(fail\w*|failure) to move'),
    ('SDP-17', r'u-?turn'),
    ('SDP-02', r'\btires?\b|\btyres?\b'),
    ('SDP-08', r'phone|distract'),
    ('SDP-06', r'tailgat|safe(ty)? distance|too clos'),
    ('SDP-01', r'swerv'),
    ('SDP-10', r'crossroad|sudden turn|turn\w* suddenly|triangle|tringle'),
    ('SDP-12', r'without ensuring|ensuring (it|the road) is clear|without checking'),
    ('SDP-16', r'dangerous'),
    ('SDP-11', r'overtak'),
    ('SDP-04', r'block|obstruct|stopp|stops (in|on)'),
]
NORMAL_PATTERN = r'^(no\b|none\b|there is no)|no (traffic )?violation|normal driving|standard driving|correct(ly)? compl'


def map_category(answer):
    """Map a free-text violation answer to a catalog class (normal subclasses by setting), or None."""
    text = ' '.join((answer or '').lower().split())
    if re.search(NORMAL_PATTERN, text):
        if re.search(r'signal|traffic light', text):
            return 'SDP-20'
        if re.search(r'residential|neighbou?rhood', text):
            return 'SDP-19'
        return 'SDP-18'
    for key, pattern in CATEGORY_PATTERNS:
        if re.search(pattern, text):
            return key
    return None


def amounts(answer):
    """Fine (AED) and black points stated in an answer, or None when absent."""
    text = (answer or '').lower().replace(',', '')
    fine = re.search(r'(?:aed|dhs|dirhams?)\s*(\d+)|(\d+)\s*(?:aed|dhs|dirhams?)', text)
    points = re.search(r'(\d+)\s*(?:traffic\s*)?black points?', text)
    no_penalty = bool(re.search(r'\bno (fine|penalty)|no fine, black points|so no fine', text))
    return dict(fine=int(next(g for g in fine.groups() if g)) if fine else (0 if no_penalty else None),
                points=int(points.group(1)) if points else
                (0 if no_penalty or re.search(r'no black points|^none', text) else None))
