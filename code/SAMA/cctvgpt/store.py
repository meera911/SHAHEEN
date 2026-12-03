"""Persistent account, analysis, review, conversation, and report records."""
import json
import os
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from werkzeug.security import generate_password_hash
from models import MODELS, model_key
from regulations import sync_catalog
from evidence import evidence_frames,visual_review_frame
from review_support import evidence_label, evidence_issue
from supplied_reference import reference_for_source
from chat_policy import answer_for_display

HERE = Path(__file__).resolve().parent
SDP = HERE.parents[1]
DATA = Path(os.environ.get('CCTVGPT_DATA_DIR', HERE / 'var')).resolve()
DATABASE = DATA / 'cctvgpt.sqlite3'
NOTE = ('Model findings are Potential Violations. Results may be incomplete or incorrect and require '
        'authorized human review before enforcement. SHAHEEN does not automatically issue fines.')


def now():
    return datetime.now(timezone.utc).isoformat()


def ident(prefix):
    return prefix + '-' + secrets.token_hex(6).upper()


def dump(value):
    return json.dumps(value, ensure_ascii=False)


@contextmanager
def db():
    connection = sqlite3.connect(DATABASE, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute('PRAGMA foreign_keys=ON')
    try:
        yield connection
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def user_json(row):
    return {k: row[k] for k in ('id', 'username', 'name', 'email', 'organization', 'role', 'language')} | {
        'preferences': json.loads(row['preferences'])}


def notify(connection, user_id, kind, title, analysis_id=None, report_id=None):
    user = connection.execute('SELECT preferences FROM users WHERE id=?', (user_id,)).fetchone()
    if user and json.loads(user['preferences']).get(kind, True):
        connection.execute('INSERT INTO notifications(user_id,kind,title,analysis_id,report_id,created_at) VALUES(?,?,?,?,?,?)',
                           (user_id, kind, title, analysis_id, report_id, now()))


def import_saved_results(connection):
    """Add actual per-model results incrementally; keep reviews and conversations intact."""
    dataset_path = SDP / 'SDP-sama/dataset.json'
    if not dataset_path.exists():
        return
    keys = os.environ.get('CCTVGPT_IMPORT_MODELS', 'sama-4b,sama-8b').split(',')
    for row in json.loads(dataset_path.read_text())['videos']:
        pieces = [int(x.strip()) for x in row['video_id'].split('.')]
        base_id = f'AN-{pieces[0]:03d}-{pieces[1]:03d}'
        class_id = f'SDP-{pieces[0]:02d}'
        name = row['reference']['violation_type'].strip()
        connection.execute('INSERT OR IGNORE INTO rules(id,name_en,category,description,aliases,source_title,example_id) VALUES(?,?,?,?,?,?,?)',
            (class_id, name[:1].upper() + name[1:], 'Project dataset category',
             'Category from the SDP annotation taxonomy. A verified regulatory description has not been supplied.',
             dump([name]), 'SDP annotation taxonomy; not a verified regulation source', base_id))
        for key in keys:
            config = MODELS[key]
            analysis_id = base_id if key == 'sama-4b' else base_id.replace('AN-', 'AN8-', 1)
            existing = connection.execute('SELECT record FROM analyses WHERE id=?', (analysis_id,)).fetchone()
            if existing:
                saved = json.loads(existing['record'])
                if saved.get('mask_root') and Path(saved.get('overlay_path', '')).is_file():
                    continue
            native = SDP / ('SDP-sama/full_masks_' + config['suffix']) / row['video_id']
            text_path = SDP / ('SDP-sama/video_tests_' + config['suffix']) / (row['video_id'] + '.json')
            if not text_path.exists():
                continue
            try:
                output = json.loads(text_path.read_text())
                summary = next((p['prediction'] for p in output['predictions'] if p['track_id'] is None), '')
                native_meta = json.loads((native / 'result.json').read_text()) if (native / 'result.json').exists() else {}
            except (OSError, ValueError, KeyError):
                continue
            if not summary.strip():
                continue
            masks_ready = native_meta.get('state') == 'complete' and (native / 'overlay.mp4').is_file()
            if key == 'sama-4b' and not masks_ready:
                continue
            if existing:
                if masks_ready:
                    saved.update(mask_root=str(native), overlay_path=str(native / 'overlay.mp4'), tracks=row['tracks'])
                    connection.execute('UPDATE analyses SET record=?,revision=revision+1 WHERE id=?', (dump(saved), analysis_id))
                continue
            record = dict(video_id=row['video_id'], width=row['width'], height=row['height'],
                frame_count=row['frame_count'], fps=row['fps'], duration=row['frame_count'] / row['fps'],
                tracks=row['tracks'] if masks_ready else [], mask_root=str(native) if masks_ready else None,
                overlay_path=str(native / 'overlay.mp4') if masks_ready else None,
                size_bytes=Path(row['video']).stat().st_size, dataset_class_id=class_id,
                source_upload_date=None, model_key=key, model=config['label'] + ' / NF4 language model', model_fine_tuned=False,
                evidence_source='SAMA integrated SAM2 masks; one annotation anchor box per target',
                description_source='Saved SAMA scene description; reference captions are excluded',
                instruction='', target='', preview_path=None)
            timestamp = now()
            connection.execute('INSERT OR IGNORE INTO analyses(id,user_id,filename,source_path,created_at,completed_at,status,summary,record,origin) VALUES(?,?,?,?,?,?,?,?,?,?)',
                (analysis_id, 1, Path(row['video']).name, row['video'], timestamp,
                 datetime.fromtimestamp(text_path.stat().st_mtime, timezone.utc).isoformat(),
                 'completed', summary, dump(record), 'imported'))
            connection.execute('INSERT INTO messages(analysis_id,role,content,created_at) VALUES(?,?,?,?)',
                (analysis_id, 'assistant', summary, timestamp))
    if os.environ.get('CCTVGPT_IMPORT_REGULATIONS', '1') == '1':
        sync_catalog(connection, SDP / 'Annotations/Violations.xlsx')


def init_store():
    DATA.mkdir(parents=True, exist_ok=True, mode=0o700)
    for name in ['uploads', 'jobs', 'reports', 'cache', 'outbox']:
        (DATA / name).mkdir(exist_ok=True, mode=0o700)
    with db() as connection:
        connection.execute('PRAGMA journal_mode=WAL')
        connection.executescript('''
        CREATE TABLE IF NOT EXISTS users(
          id INTEGER PRIMARY KEY,username TEXT UNIQUE NOT NULL,name TEXT NOT NULL,email TEXT UNIQUE NOT NULL,
          password_hash TEXT NOT NULL,organization TEXT NOT NULL DEFAULT '',role TEXT NOT NULL DEFAULT 'Reviewer',
          language TEXT NOT NULL DEFAULT 'en',preferences TEXT NOT NULL,created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS resets(token_hash TEXT PRIMARY KEY,user_id INTEGER NOT NULL REFERENCES users(id),expires REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS rules(id TEXT PRIMARY KEY,name_en TEXT NOT NULL,name_ar TEXT,category TEXT,
          description TEXT,aliases TEXT NOT NULL,fine TEXT,black_points TEXT,impoundment TEXT,suspension TEXT,
          conditions TEXT,official_code TEXT,source_title TEXT,source_url TEXT,verified_at TEXT,example_id TEXT);
        CREATE TABLE IF NOT EXISTS analyses(id TEXT PRIMARY KEY,user_id INTEGER NOT NULL REFERENCES users(id),
          filename TEXT NOT NULL,source_path TEXT NOT NULL,created_at TEXT NOT NULL,completed_at TEXT,
          status TEXT NOT NULL,finding TEXT NOT NULL DEFAULT 'unclassified',summary TEXT NOT NULL DEFAULT '',
          error TEXT,record TEXT NOT NULL,origin TEXT NOT NULL,revision INTEGER NOT NULL DEFAULT 1);
        CREATE INDEX IF NOT EXISTS analysis_owner_date ON analyses(user_id,created_at);
        CREATE TABLE IF NOT EXISTS detections(id TEXT PRIMARY KEY,analysis_id TEXT NOT NULL REFERENCES analyses(id),
          class_id TEXT NOT NULL REFERENCES rules(id),explanation TEXT NOT NULL,start_time REAL,end_time REAL,
          object_id INTEGER,confidence REAL,source TEXT NOT NULL DEFAULT 'reviewer',created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY,analysis_id TEXT NOT NULL REFERENCES analyses(id),
          role TEXT NOT NULL,content TEXT NOT NULL,detection_id TEXT,created_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY,user_id INTEGER NOT NULL REFERENCES users(id),
          analysis_id TEXT REFERENCES analyses(id),kind TEXT NOT NULL,status TEXT NOT NULL,stage TEXT NOT NULL,
          payload TEXT NOT NULL,result TEXT,error TEXT,cancel_requested INTEGER NOT NULL DEFAULT 0,
          created_at TEXT NOT NULL,updated_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS reports(id TEXT PRIMARY KEY,user_id INTEGER NOT NULL REFERENCES users(id),
          analysis_id TEXT NOT NULL REFERENCES analyses(id),created_at TEXT NOT NULL,snapshot TEXT NOT NULL,
          pdf_path TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS notifications(id INTEGER PRIMARY KEY,user_id INTEGER NOT NULL REFERENCES users(id),
          kind TEXT NOT NULL,title TEXT NOT NULL,analysis_id TEXT,report_id TEXT,created_at TEXT NOT NULL,read INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS catalog_imports(sha256 TEXT PRIMARY KEY,source TEXT NOT NULL,imported_at TEXT NOT NULL,rows INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS dialogue_reviews(
          analysis_id TEXT PRIMARY KEY REFERENCES analyses(id) ON DELETE CASCADE,
          source_video_sha256 TEXT NOT NULL,review_sha256 TEXT NOT NULL,schema_version TEXT NOT NULL,
          answers TEXT NOT NULL,reviewed_by_user_id INTEGER NOT NULL REFERENCES users(id),reviewed_at TEXT NOT NULL);
        ''')
        columns = {row['name'] for row in connection.execute('PRAGMA table_info(detections)')}
        for column in ['start_frame', 'end_frame', 'key_frame']:
            if column not in columns:
                connection.execute('ALTER TABLE detections ADD COLUMN ' + column + ' INTEGER')
        for column in ['evidence_basis', 'source_reference']:
            if column not in columns:
                connection.execute('ALTER TABLE detections ADD COLUMN ' + column + ' TEXT')
        columns = {row['name'] for row in connection.execute('PRAGMA table_info(messages)')}
        if 'answer_source' not in columns:
            connection.execute('ALTER TABLE messages ADD COLUMN answer_source TEXT')
        if 'generation' not in columns:
            connection.execute('ALTER TABLE messages ADD COLUMN generation TEXT')
        columns = {row['name'] for row in connection.execute('PRAGMA table_info(analyses)')}
        for column in ['reviewed_class_id','reviewed_at']:
            if column not in columns:
                connection.execute('ALTER TABLE analyses ADD COLUMN ' + column + ' TEXT')
        if not connection.execute('SELECT 1 FROM users LIMIT 1').fetchone():
            connection.execute('INSERT INTO users(username,name,email,password_hash,organization,preferences,created_at) VALUES(?,?,?,?,?,?,?)',
                ('demo', 'Demo Reviewer', 'demo@cctvgpt.local', generate_password_hash('DemoCCTV2026!'),
                 'SDP Research Workspace', dump(dict(analysis_completed=True, analysis_failed=True, report_ready=True, announcements=True)), now()))
        import_saved_results(connection)
        # An interrupted worker is never presented as still running after a restart.
        stale = connection.execute("SELECT id,analysis_id,kind FROM jobs WHERE status='running'").fetchall()
        for job in stale:
            connection.execute("UPDATE jobs SET status='failed',stage='Interrupted',error=?,updated_at=? WHERE id=?",
                ('The server stopped during this operation. Retry to continue.', now(), job['id']))
            if job['kind'] == 'analysis':
                connection.execute("UPDATE analyses SET status='failed',error=? WHERE id=?",
                    ('Analysis was interrupted. Retry to continue.', job['analysis_id']))
    os.chmod(DATABASE, 0o600)


def owned_analysis(connection, analysis_id, user_id):
    return connection.execute('SELECT * FROM analyses WHERE id=? AND user_id=?', (analysis_id, user_id)).fetchone()


def serialize_analysis(connection, row, full=False):
    record = json.loads(row['record'])
    detections = [dict(r) for r in connection.execute('SELECT * FROM detections WHERE analysis_id=? ORDER BY created_at,id', (row['id'],))]
    for detection in detections:
        rule = connection.execute('SELECT * FROM rules WHERE id=?', (detection['class_id'],)).fetchone()
        detection['rule'] = dict(rule) if rule else None
        detection['evidence_frames'] = evidence_frames(record, detection)
        detection['evidence_basis_label'] = evidence_label(detection)
        detection['evidence_issue'] = evidence_issue(detection)
    value = {k: row[k] for k in ['id', 'filename', 'created_at', 'completed_at', 'status', 'finding', 'summary', 'error', 'origin', 'revision','reviewed_class_id','reviewed_at']}
    value['summary']=answer_for_display(value['summary'])
    value.update(duration=record.get('duration'), fps=record.get('fps'), frame_count=record.get('frame_count'),
        tracks=record.get('tracks', []), detections=detections, size_bytes=record.get('size_bytes'),
        has_video=Path(row['source_path']).is_file(), has_masks=bool(record.get('mask_root') and Path(record['mask_root']).is_dir()),
        has_overlay=bool(record.get('overlay_path') and Path(record['overlay_path']).is_file()),
        model=record.get('model'), model_key=model_key(record), model_fine_tuned=bool(record.get('model_fine_tuned')),
        experimental_test=bool(record.get('experimental_test')),adapter_sha256=record.get('adapter_sha256'),
        model_suggestion=record.get('model_suggestion'),class_predictions_available=bool(record.get('model_suggestion')),
        model_confidence_available=False, review_required=row['finding'] == 'unclassified')
    value['context_frames'] = evidence_frames(record)
    if full:
        reference=reference_for_source(row['source_path'])
        if reference.get('available') and reference['frame_count']!=record.get('frame_count'):
            reference=dict(available=False,status='metadata_mismatch',message='The saved frame count does not match the supplied reference.')
        value['supplied_reference']=reference
        value['visual_review_frame']=(visual_review_frame(reference,record,row['origin']=='imported')
                                      if row['finding']!='none' else None)
        value['has_preview']=bool(record.get('preview_path'))
        value['related_models'] = [dict(id=r['id'], summary=answer_for_display(r['summary']), model=json.loads(r['record']).get('model'), model_key=model_key(json.loads(r['record']))) for r in connection.execute(
            "SELECT id,record,summary FROM analyses WHERE user_id=? AND source_path=? AND id<>? AND status='completed'", (row['user_id'], row['source_path'], row['id']))]
        value['messages'] = [dict(r) for r in connection.execute('SELECT id,role,content,detection_id,created_at,answer_source,generation FROM messages WHERE analysis_id=? ORDER BY id', (row['id'],))]
        for message in value['messages']:
            if message['generation']:message['generation']=json.loads(message['generation'])
            message['content']=answer_for_display(message['content'],message['role'],message['answer_source'],message['generation'])
        saved=connection.execute("SELECT result FROM jobs WHERE analysis_id=? AND user_id=? AND kind='shoulder' AND status='completed' ORDER BY created_at DESC LIMIT 1",
            (row['id'],row['user_id'])).fetchone()
        if saved:
            report=json.loads(saved['result'])
            value['shoulder_evidence']=dict(state=report.get('state'),passes=len(report.get('passes',[])),incursions=len(report.get('incursions',[])))
        value['jobs'] = [dict(r) for r in connection.execute('SELECT id,kind,status,stage,error,created_at FROM jobs WHERE analysis_id=? ORDER BY created_at DESC LIMIT 8', (row['id'],))]
        value.update(instruction=record.get('instruction', ''), target=record.get('target', ''),
            evidence_source=record.get('evidence_source'), description_source=record.get('description_source'))
    return value
