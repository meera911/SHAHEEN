#!/usr/bin/env python3
"""Validate a native-catalog adapter (V10, V11) in the real SHAHEEN worker before it is offered for research tests.

Launch only through v9_controller.py:  SDP_RUN=v10 v9_controller.py runtime
1. writes SDP-sama/multiturn_8b_RUN/adapter_release.json (research only: passed / quality_review_passed stay false);
2. runs cctvgpt/model_worker.py on the bounded 16-frame fixture: analysis, then the violation question, then the
   penalty question with the real conversation history;
3. only if every check passes, sets runtime_smoke_passed (SHAHEEN then lists the model as testable).
"""
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import v9_common as v9
from resume_work import GPU_UUID

FIXTURE = 'AN8R-01BC7F8031C8'  # the same 16-frame analysis Codex used for the V6 runtime check


def release_file():
    key = f'sama-8b-shaheen-{v9.RUN}'
    weights = v9.STORE / 'adapter/adapter_model.safetensors'
    sha = v9.sha256_file(weights)
    revision = json.loads((v9.MODEL / 'weights_manifest.json').read_text())['revision']
    score = json.loads((v9.OUT / 'score_dev.json').read_text())
    if v9.RUN not in score or score[v9.RUN]['adapter_sha256'] != sha:
        raise ValueError('Score the dev evaluation of this exact adapter first (v9_score.py dev).')
    m = score[v9.RUN]['metrics']
    count = lambda text: int(text.split('/')[0])
    value = dict(
        model_key=key, adapter=str(weights.parent), adapter_sha256=sha, revision=revision,
        technical_checks_passed=True, passed=False, quality_review_passed=False, runtime_smoke_passed=False,
        native_catalog=True, evaluation_scope='development_validation',
        metrics=dict(adapted=dict(correct=count(m['violation_in_dialogue']), videos=m['videos'],
                                  direct=m['violation_direct'], category_id=m['category_id'],
                                  normal_false_positives=count(m['normal_falsely_accused']), normal_videos=m['normal_videos'],
                                  penalty_consistent_with_own_answer=m['penalty_consistent_with_own_answer'],
                                  points_consistent_with_own_answer=m['points_consistent_with_own_answer'])),
        runtime_event_timing_enabled=False,
        reason=(f"Research only: violation named correctly in {m['violation_in_dialogue']} development-validation "
                f"conversations; the penalty matched its own stated violation in {m['penalty_consistent_with_own_answer']}. "
                f"Normal clips are often reported as violations ({m['normal_falsely_accused']})."),
        evaluation_file=str(v9.OUT / 'score_dev.json'))
    return v9.OUT / 'adapter_release.json', value


def run_worker(job, folder, name):
    config = folder / f'{name}-input.json'
    v9.save_json(config, job)
    subprocess.run([str(v9.SDP / '.envs/sama/bin/python'), '-u', str(v9.SDP / 'SAMA/cctvgpt/model_worker.py'), str(config)],
                   check=True)
    return json.loads(Path(job['result']).read_text())


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID or os.environ.get('V9_CONTROLLER_PID') != str(os.getppid()):
        raise SystemExit('Run through v9_controller.py (single-GPU guard).')
    path, release = release_file()
    v9.save_json(path, release)  # runtime_smoke_passed stays false until the checks below pass
    key, sha = release['model_key'], release['adapter_sha256']
    database = v9.SDP / 'SAMA/cctvgpt/var/cctvgpt.sqlite3'
    with sqlite3.connect('file:' + str(database) + '?mode=ro', uri=True) as connection:
        row = connection.execute('SELECT source_path,record FROM analyses WHERE id=?', (FIXTURE,)).fetchone()
    if not row or not Path(row[0]).is_file():
        raise ValueError('The 16-frame runtime fixture is unavailable.')
    record = json.loads(row[1])
    if record['frame_count'] != 16:
        raise ValueError('Only the bounded 16-frame runtime fixture is allowed.')
    for name in ['mask_root', 'overlay_path', 'preview_path', 'model_suggestion', 'dataset_class_id', 'supplied_reference']:
        record.pop(name, None)
    record.update(model_key=key, tracks=[], target='the white SUV', experimental_test=True, adapter_sha256=sha)
    folder = v9.STORE / 'runtime_smoke'
    folder.mkdir(exist_ok=True)
    question = 'Describe the visible road scene and the white SUV.'
    base = dict(source=row[0], directory=str(folder), runtime_validation=True, detections=[],
                progress=str(folder / 'progress.json'))
    v9.progress('runtime', step='analysis')
    result = run_worker(dict(base, kind='analysis', record=record, question=question, target='the white SUV',
                             result=str(folder / 'result.json')), folder, 'analysis')
    saved = result['record']
    masks = list((Path(saved['mask_root']) / 'track_0').glob('frame_*.png'))
    if len(masks) != 16 or result['generation']['engine'] != 'SAMA' or result['generation']['adapter_sha256'] != sha:
        raise ValueError('Analysis did not run SAMA with this adapter and native masks.')
    history = [dict(role='user', content=question), dict(role='assistant', content=result['generation']['model_output'])]
    turns = []
    for number, follow in enumerate([v9.VIOLATION, v9.PENALTY], 1):
        v9.progress('runtime', step=f'follow-up {number}')
        reply = run_worker(dict(base, kind='chat', record=saved, target='', question=follow, history=history,
                                result=str(folder / f'followup{number}.json')), folder, f'followup{number}')
        g = reply['generation']
        if g['adapter_sha256'] != sha or g['cached_response'] is not False or g['history_messages_used'] != len(history):
            raise ValueError(f'Follow-up {number} did not use this adapter with the real conversation history.')
        if g.get('catalog_prediction') is not None or g.get('catalog_reference') is not None or reply['answer_source'] != 'sama_model':
            raise ValueError(f'Follow-up {number} used injected catalog facts; V10 must answer from the model itself.')
        turns.append(dict(question=follow, answer=reply['answer'], history_messages_used=g['history_messages_used']))
        history += [dict(role='user', content=follow), dict(role='assistant', content=reply['answer'])]
    smoke = dict(passed=True, model_key=key, adapter_sha256=sha, scope='Runtime integration only, not accuracy approval',
                 real_source_frames=16, native_masks=len(masks), analysis_answer=result['answer'], followups=turns,
                 injected_catalog_facts=False, production_database_modified=False)
    v9.save_json(v9.OUT / 'runtime_smoke.json', smoke)
    release['runtime_smoke_passed'] = True
    v9.save_json(path, release)
    v9.save_json(v9.OUT / 'runtime.json', dict(smoke, completed=True))
    print(json.dumps(smoke, indent=2))


if __name__ == '__main__':
    sys.exit(main())
