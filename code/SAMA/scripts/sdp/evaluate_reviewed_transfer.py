"""Frozen SAMA-8B transfer and controlled history ablations."""
import argparse
import fcntl
import time
from pathlib import Path

import reviewed_history_repair as repair
import reviewed_pilot_contract as pilot
from test_sama_videos import save_json

OUT = pilot.SDP / 'SDP-sama/reviewed_8b_transfer_v1'
TEMPORAL = pilot.SDP / 'SDP-sama/temporal_groundtruth_v1'
V6 = pilot.RELEASE.parent
ACTOR = 'Which vehicle or road user is involved in that behavior?'
REPAIR_SHA = '6e6c51e361315bfe38e7d807fac39adbbce593e7972c8d5761f30920d642229b'


def design():
    six = pilot.preflight()['cases']
    trained = {r['source_video_sha256'] for r in pilot.rows(V6 / 'train.jsonl')} | {r['sha'] for r in six}
    selected = []
    trained_ids = {r['video_id'] for r in pilot.rows(V6 / 'train.jsonl')} | set(pilot.IDS)
    classes = {r['video_id'].split('.')[0] for r in six} | {'19'}
    for split in ('development', 'validation', 'test'):
        for row in pilot.rows(TEMPORAL / (split + '.jsonl')):
            if row['video_id'].split('.')[0] not in classes or not row['video_available']:
                continue
            sha = row['source_video_sha256']
            vid = row['video_id']
            if vid in trained_ids or sha in trained or sha != pilot.digest(Path(row['video'])):
                raise ValueError('Training overlap or source mismatch ' + vid)
            selected.append(dict(video_id=vid, split=split, source=row['video'], sha=sha, frames=row['frame_count'],
                                 category=row['class_id'], event=row['has_violation'], reference=row['messages'][1]['content']))
    if len(set(r['sha'] for r in selected)) != len(selected) or not selected:
        raise ValueError('Empty or duplicated transfer sample')
    adapters = {}
    for key, record, expected in [('v6', pilot.RELEASE, pilot.V6_SHA), ('six', pilot.OUT/'train.json', repair.PARENT_SHA),
                                  ('repair', repair.OUT/'train.json', REPAIR_SHA)]:
        folder = pilot.read(record)['adapter']
        if pilot.digest(Path(folder)/'adapter_model.safetensors') != expected:
            raise ValueError('Adapter changed ' + key)
        adapters[key] = dict(folder=folder, sha=expected)
    return dict(cases=selected, adapters=adapters, v6_training_manifest=pilot.digest(V6/'train.jsonl'),
                pilot_design=pilot.signature(), repair_raw=pilot.digest(repair.OUT/'repair_raw.json'),
                population='All available development, validation and test clips for the six-clip categories, plus SDP-19 normal residential driving. Source ID and file hash disjoint from V6 training and both six-clip adapters. These historical splits have already been used in project evaluation.',
                scoring='Compare exact constrained IDs and category meaning of direct and dialogue type answers to supplied class. For events require the distinguishing action. For normal driving require an explicit clear or a description of ordinary conduct, with no accusation. Track normal accusations separately. An incident or a vague unsafe maneuver alone does not identify the event class.',
                dialogue='Scene, actor and type, using only the two earlier answers from this model on this video. Direct type has empty history. Category IDs are a separate constrained decode.',
                sampling='32 uniformly spaced whole-video frames, up to five dense frames, no annotation interval or case ID in prompts.',
                ablation='On 12.1 hold visual tensor, adapter and type question fixed. Compare empty, scene only, actor only, full 20.1 history, a synthetic signal-removed history, a neutral synthetic history, and the same-video history.')


def features(model, case, *, images=None, chat_questions=None, include_id=True):
    import cv2
    import numpy as np
    import torch
    from run_sama import read_frames
    cv2.setNumThreads(1)
    if images is None:
        images = read_frames(case['source'], pilot.split_indices(case['frames']))
    dense = np.linspace(0, len(images)-1, 5).round().astype(int).tolist()
    result = {}
    with torch.inference_mode():
        pixels = torch.stack([model.transformer(image) for image in images]).to('cuda', dtype=torch.float16)
        tasks = [('chat', chat_questions or [pilot.SCENE, ACTOR, pilot.CATEGORY])]
        if include_id:
            tasks.append(('id', [pilot.CATEGORY]))
        for kind, questions in tasks:
            with torch.autocast('cuda', dtype=torch.float16, enabled=kind == 'id'):
                encoded = torch.cat([model.extract_feature(batch) for batch in pixels.split(2)])
                for q in questions:
                    tokens = model.spatial_temporal_token_generation(encoded, [[q]], [len(images)], None, None, None, None, None)
                    visual = torch.cat([encoded[dense].flatten(0, 1), tokens[0].reshape(-1, encoded.shape[-1])]).cpu().half()
                    if visual.shape != (1280+len(images),4096) or not torch.isfinite(visual).all():
                        raise ValueError('Invalid visual tokens ' + case['video_id'])
                    result[kind, q] = visual
                del encoded, tokens
    return result


def ablate(generate, trained, reference):
    host = reference['controls']['20.1']['fixed']['reply']
    history = host['history']
    removed = [dict(m) for m in history]
    removed[1]['content'] = 'A dark SUV waits in a turn lane. Cars in adjacent lanes continue straight through the junction.'
    neutral = [dict(m) for m in history]
    neutral[1]['content'] = 'There is traffic on a road.'
    neutral[3]['content'] = 'A vehicle is visible.'
    conditions = {'empty': [], 'scene_only': history[:2], 'actor_only': history[2:], 'full': history,
                  'signal_removed': removed, 'neutral': neutral, 'same_video': reference['cases']['12.1']['turns'][2]['history']}
    visual = pilot.load_visual(trained, pilot.CATEGORY, 'chat')
    answers = {arm: generate(pilot.CATEGORY, visual, 'chat', h) for arm, h in conditions.items()}
    if answers['full']['tokens'] != host['tokens'] or answers['empty']['tokens'] != reference['cases']['12.1']['direct_type']['tokens']:
        raise ValueError('Fixed-history or standalone control did not reproduce the original run')
    return dict(video='12.1', history_video='20.1', visual_sha=pilot.tensor_sha(visual), answers=answers)


def evaluate(d):
    import torch
    from finetune_8b_v2_pilot import category_menu
    import finetune_sama_8b as engine
    from safetensors.torch import load_file
    model,tok = pilot.setup()
    engine.ROOT = OUT
    bank = {}
    for case in d['cases']:
        engine.progress('Encoding transfer footage', video=case['video_id'])
        bank[case['video_id']] = features(model, case)
    meta,menu = pilot.metadata(model),category_menu()
    language = pilot.language_eval(model, d['adapters']['v6']['folder'])
    torch.cuda.empty_cache()
    sha = pilot.digest(OUT/'design.json')
    for key,adapter in d['adapters'].items():
        if key != 'v6':
            repair.load_weights(language, load_file(str(Path(adapter['folder'])/'adapter_model.safetensors')))
        path = OUT/(key + '_raw.json')
        raw = pilot.read(path) if path.exists() else dict(design=sha, adapter=adapter['sha'], cases={})
        if raw['design'] != sha or raw['adapter'] != adapter['sha']:
            raise ValueError('Incomplete run has different inputs')
        def generate(q, visual, kind, history=()):
            return pilot.cached_generate(language, meta, tok, q, visual, menu, kind, history)
        for vid,visuals in bank.items():
            if vid in raw['cases']:
                continue
            engine.progress('Generating transfer dialogues', adapter=key, video=vid)
            item = dict(category=generate(pilot.CATEGORY, visuals['id',pilot.CATEGORY], 'id'),
                        direct=generate(pilot.CATEGORY, visuals['chat',pilot.CATEGORY], 'chat'), turns=[])
            h = []
            for q in [pilot.SCENE, ACTOR, pilot.CATEGORY]:
                answer = generate(q, visuals['chat',q], 'chat', h)
                item['turns'].append(answer)
                h.extend([dict(role='user',content=q),dict(role='assistant',content=answer['text'])])
            raw['cases'][vid] = item
            save_json(path, raw)
        if key == 'repair':
            engine.progress('Testing isolated conversation turns', adapter=key)
            case = next(r for r in pilot.preflight()['cases'] if r['video_id']=='12.1')
            ablation = ablate(generate, case, pilot.read(repair.OUT/'repair_raw.json'))
            ablation['design'] = sha
            save_json(OUT/'ablation.json', ablation)
    save_json(OUT/'evaluate.json', dict(completed=True, design=sha, videos=len(bank), adapters=list(d['adapters']),
                                       peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20)))


def main():
    import run_8b_finetuning as guard
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare','run','evaluate'])
    stage = parser.parse_args().stage
    d = design()
    path = OUT/'design.json'
    if stage == 'prepare' and not path.exists():
        OUT.mkdir(exist_ok=True)
        save_json(path, d)
        return
    if d != pilot.read(path):
        raise ValueError('Prepared study inputs have changed')
    if stage == 'evaluate':
        evaluate(d)
    elif stage == 'run':
        guard.ROOT = OUT
        with (pilot.LOGS/'.8b_finetuning.lock').open('a') as once,(pilot.LOGS/'.pipeline.lock').open('a') as pipeline:
            fcntl.flock(once,fcntl.LOCK_EX|fcntl.LOCK_NB)
            fcntl.flock(pipeline,fcntl.LOCK_EX)
            deadline = time.monotonic()+60
            while not guard.fans_ready():
                if time.monotonic() > deadline:
                    raise RuntimeError('GPU 1 fan readiness timeout')
                time.sleep(1)
            guard.run([guard.PYTHON,'-u',str(Path(__file__).resolve()),'evaluate'], 'Frozen SAMA-8B transfer evaluation')
            if pilot.read(OUT/'evaluate.json')['design'] != pilot.digest(path):
                raise ValueError('Missing transfer evaluation')
            guard.status('Frozen SAMA-8B transfer evaluation complete')


if __name__ == '__main__':
    main()
