"""Explicit model selection; the larger checkpoint is enabled only after a real smoke test."""
import json
import time
import hashlib
from functools import lru_cache
from pathlib import Path

SDP = Path(__file__).resolve().parents[2]
MODELS = {
    'sama-4b': dict(label='SAMA-4B', directory='SAMA_4B', suffix='4b'),
    'sama-8b': dict(label='SAMA-8B', directory='SAMA_8B', suffix='8b'),
    'sama-8b-shaheen': dict(label='SAMA-8B SHAHEEN adapter (experimental)', directory='SAMA_8B', suffix='8b_shaheen',experimental=True),
    'sama-8b-shaheen-v4': dict(label='SAMA-8B v4 (research)',directory='SAMA_8B',suffix='8b_shaheen_v4',experimental=True,
        release_file='SDP-sama/multiturn_8b_v4/adapter_release.json'),
    'sama-8b-shaheen-v6': dict(label='SAMA-8B v6 (research)',directory='SAMA_8B',suffix='8b_shaheen_v6',experimental=True,
        release_file='SDP-sama/multiturn_8b_v6/adapter_release.json'),
    # V10 answers fine / black-points / impoundment questions itself (no injected catalog facts).
    'sama-8b-shaheen-v10': dict(label='SAMA-8B v10 (research)',directory='SAMA_8B',suffix='8b_shaheen_v10',experimental=True,
        release_file='SDP-sama/multiturn_8b_v10/adapter_release.json',native_catalog=True),
    # V11 = V10 + larger catalog drill + 'no violation' clips; best dev multi-turn scores (2026-12-03).
    'sama-8b-shaheen-v11': dict(label='SHAHEEN AI · SAMA-8B v11',directory='SAMA_8B',suffix='8b_shaheen_v11',experimental=True,
        release_file='SDP-sama/multiturn_8b_v11/adapter_release.json',native_catalog=True),
}


def is_adapted(key):return bool(MODELS.get(key,{}).get('experimental'))


def model_key(record):
    key = record.get('model_key')
    if key is None:
        key = 'sama-8b' if '8B' in record.get('model', '') else 'sama-4b'
    if key not in MODELS:
        raise ValueError('Choose a supported SAMA model.')
    return key


def checkpoint(key):
    if key not in MODELS:
        raise ValueError('Choose a supported SAMA model.')
    return SDP / '.checkpoints' / MODELS[key]['directory']


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def adapter_release(key='sama-8b-shaheen'):
    if MODELS.get(key,{}).get('release_file'):return read_json(SDP/MODELS[key]['release_file'])
    current=SDP/'SDP-sama/current_8b_adapter_release.json'
    return read_json(current if current.exists() else SDP/'SDP-sama/multiturn_8b/adapter_release.json')


@lru_cache(maxsize=8)
def adapter_digest(path,modified,size,inode,changed):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def approved_adapter(release,revision):
    if not (release.get('passed') is True and release.get('technical_checks_passed') is True and
            release.get('quality_review_passed') is True and release.get('revision')==revision):return False
    path=Path(release.get('adapter',''))/'adapter_model.safetensors'
    try:
        stat=path.stat()
        return (path.parent/'adapter_config.json').is_file() and release.get('adapter_sha256')==adapter_digest(str(path),stat.st_mtime_ns,stat.st_size,stat.st_ino,stat.st_ctime_ns)
    except OSError:return False


def testable_adapter(release,revision):
    if release.get('runtime_smoke_passed') is not True:return False
    candidate=dict(release,passed=True,quality_review_passed=True)
    return approved_adapter(candidate,revision)


def model_status(key):
    path = checkpoint(key)
    manifest = read_json(path / 'weights_manifest.json')
    files = manifest.get('files', [])
    present = bool(files) and (path / 'sdp_runtime.json').is_file() and all(
        (path / item['filename']).is_file() and (path / item['filename']).stat().st_size == item['size'] for item in files)
    smoke = read_json(path / 'runtime_tested.json')
    ready = present and (key == 'sama-4b' or (
        smoke.get('passed') is True and smoke.get('revision') == manifest.get('revision')))
    release = adapter_release(key) if is_adapted(key) else {}
    if is_adapted(key):
        ready = ready and approved_adapter(release,manifest.get('revision'))
    progress = read_json(SDP / 'logs/sama_8b_download.json') if key == 'sama-8b' else {}
    batch = read_json(SDP / 'logs/sama_8b_pipeline.json') if key == 'sama-8b' else {}
    if batch and batch.get('stage') != 'Complete' and time.time() - batch.get('updated_at', 0) > 60:
        try:
            pid = int((SDP / 'logs/sama_8b_pipeline.pid').read_text())
            running = b'run_sama_8b_pipeline.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
        except (OSError, ValueError):
            running = False
        if not running:
            batch = batch | dict(stage='Stopped; resume required', interrupted=True)
    testable=bool(is_adapted(key) and present and smoke.get('passed') is True and
        smoke.get('revision')==manifest.get('revision') and testable_adapter(release,manifest.get('revision')))
    return dict(id=key, label=MODELS[key]['label'], ready=ready, testable=testable, downloaded=present, experimental=is_adapted(key),
        state='ready' if ready else 'needs_review' if release.get('quality_review_passed') is False else 'testing' if present else progress.get('state', 'not_downloaded'),
        reason=release.get('reason'),evaluation=release.get('metrics'),
        evaluation_scope=release.get('evaluation_scope','fresh_test'),
        download=progress, batch=batch)


def require_model(key,allow_experimental_test=False):
    status = model_status(key)
    if not status['ready'] and not (allow_experimental_test and status.get('testable')):
        raise ValueError(status.get('reason') or status['label'] + ' is not ready yet. Download and GPU validation must finish first.')
    return checkpoint(key)


def all_models():
    return [model_status(key) for key in MODELS if not is_adapted(key) or adapter_release(key)]
