#!/usr/bin/env python3
"""SHAHEEN local interface. Run with the dedicated lightweight UI environment."""
import argparse
import fcntl
import functools
import hashlib
import json
import os
import re
import secrets
import subprocess
import threading
import signal
import sys
import time
import tempfile
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from flask import Flask, request, session, jsonify, send_file, render_template, abort
from werkzeug.exceptions import HTTPException
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

from store import DATA, HERE, SDP, NOTE, db, dump, ident, init_store, now, notify, owned_analysis, serialize_analysis, user_json
from jobs import enqueue, gpu_status, start_queue, stop_queue, PYTHON
from models import MODELS, all_models, model_key, require_model, read_json, adapter_release,is_adapted
from identity import NAME, BRAND_VERSION, IDENTITY, report_presentation
from regulations import catalog_status
from evidence import evidence_frames
from supplied_reference import reference_for_source,reference_answer
from runtime_state import training_state
from project_metrics import evaluation_summary
from training_review import queue_items, export_reviews, export_dialogues, source_review_context
from review_support import EVIDENCE_BASES
from grounded_chat import answer as grounded_answer
from chat_policy import penalty_question
from dialogue_review import QUESTIONS as DIALOGUE_QUESTIONS, SCHEMA as DIALOGUE_SCHEMA, normalize_answers, review_fingerprint, saved_review

SERVER_LOCK = None
if __name__ == '__main__':
    DATA.mkdir(parents=True, exist_ok=True, mode=0o700)
    SERVER_LOCK = (DATA / 'server.lock').open('a')
    try:
        fcntl.flock(SERVER_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit('SHAHEEN is already running for this workspace. Open its existing local URL.')
init_store()
secret_path = DATA / 'secret.key'
if not secret_path.exists():
    descriptor = os.open(secret_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        stream.write(secrets.token_bytes(32))
app = Flask(__name__, static_url_path='/assets')
app.config.update(SECRET_KEY=secret_path.read_bytes(), MAX_CONTENT_LENGTH=201*1024**2,
    SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE='Strict', PERMANENT_SESSION_LIFETIME=timedelta(days=30))
MAX_BYTES = 200*1024**2
LOGIN_ATTEMPTS = {}


def error(message, code=400, fields=None):
    response = jsonify(error=message, fields=fields or {})
    response.status_code = code
    return response


def auth(function):
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        if not session.get('user_id'):
            return error('Sign in to continue.', 401)
        return function(*args, **kwargs)
    return wrapped


@app.before_request
def protect_mutations():
    if request.path.startswith('/api/') and request.method in ['POST', 'PUT', 'PATCH', 'DELETE']:
        token = session.get('csrf')
        if not token or not secrets.compare_digest(request.headers.get('X-CSRF-Token', ''), token):
            return error('Your session needs refreshing. Reload and try again.', 403)
    if request.path.startswith('/api/') or request.path.startswith('/media/'):
        session.modified = True


@app.after_request
def headers(response):
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'same-origin'
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; media-src 'self' blob:; font-src 'self'; connect-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'self'"
    if not request.path.startswith('/assets/'):
        response.headers['Cache-Control'] = 'no-store'
    return response


@app.errorhandler(Exception)
def handle_error(exc):
    if isinstance(exc, HTTPException):
        message = 'File exceeds the 200 MB upload limit.' if exc.code == 413 else exc.description
        if request.path.startswith('/api/'):
            return error(message, exc.code)
        return message, exc.code
    if isinstance(exc, ValueError):
        return error(str(exc), 400)
    app.logger.exception('Request failed')
    return error('This operation failed. Please retry.', 500)


def body():
    return request.get_json(silent=True) or {}


def get_analysis(connection, analysis_id):
    row = owned_analysis(connection, analysis_id, session['user_id'])
    if not row:
        abort(404, 'Analysis not found.')
    return row


def password_errors(password):
    return len(password) < 10 or not re.search('[a-z]', password) or not re.search('[A-Z]', password) or not re.search('[0-9]', password)


@app.get('/')
def index():
    return render_template('index.html', identity=IDENTITY)


@app.get('/api/session')
def current_session():
    session.setdefault('csrf', secrets.token_urlsafe(32))
    with db() as connection:
        user = connection.execute('SELECT * FROM users WHERE id=?', (session.get('user_id'),)).fetchone()
    return jsonify(user=user_json(user) if user else None, csrf=session['csrf'],
        config=dict(max_bytes=MAX_BYTES, max_duration=120, max_frames=3600, formats=['mp4', 'mov', 'avi'],supplied_reference_chat=True,
                    identity=IDENTITY,
                    password_policy='At least 10 characters, including uppercase, lowercase, and a number.'))


@app.post('/api/login')
def login():
    data = body()
    email = str(data.get('email', '')).strip().lower()
    password = str(data.get('password', ''))
    key = (request.remote_addr, email)
    recent = [t for t in LOGIN_ATTEMPTS.get(key, []) if time.time() - t < 300]
    if len(recent) >= 6:
        return error('Too many sign-in attempts. Try again in five minutes.', 429)
    with db() as connection:
        user = connection.execute('SELECT * FROM users WHERE lower(email)=? OR lower(username)=?', (email, email)).fetchone()
    if not user or not check_password_hash(user['password_hash'], password):
        LOGIN_ATTEMPTS[key] = recent + [time.time()]
        return error('The user ID or password is incorrect.', 401)
    LOGIN_ATTEMPTS.pop(key, None)
    session.clear()
    session.update(user_id=user['id'], csrf=secrets.token_urlsafe(32))
    session.permanent = bool(data.get('remember'))
    return jsonify(user=user_json(user), csrf=session['csrf'])


@app.post('/api/register')
def register():
    data = body()
    name, email = [str(data.get(k, '')).strip() for k in ['name', 'email']]
    password = str(data.get('password', ''))
    fields = {}
    if not 2 <= len(name) <= 100:
        fields['name'] = 'Enter a name between 2 and 100 characters.'
    if not re.fullmatch(r'[^\s@]+@[^\s@]+\.[^\s@]+', email) or len(email) > 200:
        fields['email'] = 'Enter a valid email address.'
    if password_errors(password):
        fields['password'] = 'Use 10+ characters with uppercase, lowercase, and a number.'
    if password != data.get('confirm'):
        fields['confirm'] = 'Passwords must match.'
    if fields:
        return error('Check the highlighted fields.', 422, fields)
    with db() as connection:
        if connection.execute('SELECT 1 FROM users WHERE lower(email)=?', (email.lower(),)).fetchone():
            return error('An account already uses this email.', 409, dict(email='Email is already registered.'))
        username = email.split('@')[0][:30] + '-' + secrets.token_hex(2)
        connection.execute('INSERT INTO users(username,name,email,password_hash,organization,preferences,created_at) VALUES(?,?,?,?,?,?,?)',
            (username, name, email.lower(), generate_password_hash(password), '',
             dump(dict(analysis_completed=True, analysis_failed=True, report_ready=True, announcements=True)), now()))
    return jsonify(message='Account created. You can now sign in.'), 201


@app.post('/api/recover')
def recover():
    import email.message
    email_address = str(body().get('email', '')).strip().lower()
    with db() as connection:
        user = connection.execute('SELECT * FROM users WHERE lower(email)=?', (email_address,)).fetchone()
        if user:
            token = secrets.token_urlsafe(36)
            connection.execute('DELETE FROM resets WHERE user_id=?', (user['id'],))
            connection.execute('INSERT INTO resets(token_hash,user_id,expires) VALUES(?,?,?)',
                (hashlib.sha256(token.encode()).hexdigest(), user['id'], time.time() + 1800))
            message = email.message.EmailMessage()
            message['To'], message['From'], message['Subject'] = user['email'], 'SHAHEEN <local@cctvgpt.local>', 'Reset your SHAHEEN password'
            message.set_content('This local reset link expires in 30 minutes:\nhttp://127.0.0.1:' + str(app.config.get('PORT', 8787)) + '/#/reset?token=' + token)
            (DATA / 'outbox' / (secrets.token_hex(8) + '.eml')).write_bytes(bytes(message))
    return jsonify(message='If the account exists, recovery instructions were written to the local mail outbox. Ask the workstation administrator for the reset link. No external email is sent.')


@app.post('/api/reset')
def reset():
    data = body()
    password = str(data.get('password', ''))
    if password_errors(password) or password != data.get('confirm'):
        return error('Use a valid new password and matching confirmation.', 422)
    with db() as connection:
        reset_row = connection.execute('SELECT * FROM resets WHERE token_hash=? AND expires>?',
            (hashlib.sha256(str(data.get('token', '')).encode()).hexdigest(), time.time())).fetchone()
        if not reset_row:
            return error('This reset link has expired or was already used.', 400)
        connection.execute('UPDATE users SET password_hash=? WHERE id=?', (generate_password_hash(password), reset_row['user_id']))
        connection.execute('DELETE FROM resets WHERE user_id=?', (reset_row['user_id'],))
    return jsonify(message='Password updated. Sign in with your new password.')


@app.post('/api/logout')
def logout():
    session.clear()
    return jsonify(ok=True)


@app.get('/api/system')
@auth
def system():
    with db() as connection:
        job = connection.execute("SELECT kind,stage FROM jobs WHERE status='running' LIMIT 1").fetchone()
        regulations = catalog_status(connection)
    models = all_models()
    finetuning = training_state(read_json(SDP/'logs/sama_8b_finetune_status.json'))
    evaluation=evaluation_summary()
    return jsonify(gpu=gpu_status(), model_ready=any(m['ready'] for m in models), models=models,
        active_job=dict(job) if job else None, model='SAMA-4B / SAMA-8B', fine_tuned=evaluation['fine_tuning_completed'], review_note=NOTE,
        evaluation=evaluation,
        regulations=regulations, finetuning=finetuning)


@app.get('/api/dashboard')
@auth
def dashboard():
    with db() as connection:
        rows = connection.execute('SELECT * FROM analyses WHERE user_id=?', (session['user_id'],)).fetchall()
        completed = [r for r in rows if r['status'] == 'completed']
        reviewed = [r for r in completed if r['finding'] != 'unclassified']
        positive = sum(r['finding'] == 'potential' for r in reviewed)
        negative = sum(r['finding'] == 'none' for r in reviewed)
        events = connection.execute('SELECT COUNT(*) FROM detections d JOIN analyses a ON a.id=d.analysis_id WHERE a.user_id=?', (session['user_id'],)).fetchone()[0]
        reports = connection.execute('SELECT COUNT(*) FROM reports WHERE user_id=?', (session['user_id'],)).fetchone()[0]
        recent = connection.execute('SELECT * FROM analyses WHERE user_id=? ORDER BY created_at DESC,id DESC LIMIT 5', (session['user_id'],)).fetchall()
        return jsonify(total_completed=len(completed), potential_events=events if reviewed or not rows else None,
            no_violations=negative if reviewed or not rows else None, reports=reports,
            positive_videos=positive, negative_videos=negative, unclassified=len(completed) - len(reviewed),
            processing=sum(r['status'] == 'processing' for r in rows),
            recent=[serialize_analysis(connection, r) for r in recent])


@app.get('/api/training-review')
@auth
def training_review():
    split=request.args.get('split','')
    evidence=request.args.get('evidence','')
    if split not in ['', 'train', 'validation']:
        return error('Choose training, validation, or all review clips.',422)
    if evidence not in ['', 'flagged', 'cause_or_condition', 'identifier_role']:
        return error('Choose a valid evidence-review filter.',422)
    with db() as connection:
        items=queue_items(connection,session['user_id'])
    summary=dict(total=len(items),complete=sum(row['review_state']=='complete' for row in items),
        partial=sum(row['review_state']=='partial' for row in items),
        evidence_flagged=sum(bool(row['evidence_flags']) for row in items),
        normal_clips=sum(int(row['reference_category_id'][-2:])>=18 for row in items),
        dialogue_ready=sum(row['dialogue_state']=='ready' for row in items))
    if split:items=[row for row in items if row['split']==split]
    if evidence:items=[row for row in items if row['evidence_flags'] and (evidence=='flagged' or evidence in row['evidence_flags'])]
    if request.args.get('dialogue')=='pending':items=[row for row in items if row['dialogue_state']!='ready']
    elif request.args.get('pending')=='1':items=[row for row in items if row['review_state']!='complete']
    total=len(items);page=max(1,request.args.get('page',1,type=int));per_page=20
    return jsonify(items=items[(page-1)*per_page:page*per_page],total=total,page=page,per_page=per_page,
        summary=summary,reference_labels_verified=False,fresh_test_included=False)


@app.get('/api/training-review/export')
@auth
def training_review_export():
    with db() as connection:
        rows=export_reviews(connection,session['user_id'])
    if not rows:return error('Finish at least one review with its category and required event frames/vehicle track.',409)
    return app.response_class(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows),
        mimetype='application/x-ndjson',headers={'Content-Disposition':'attachment; filename=SHAHEEN_Training_Reviews.jsonl'})


@app.get('/api/analyses/<analysis_id>/training-context')
@auth
def training_context(analysis_id):
    with db() as connection:
        row=get_analysis(connection,analysis_id)
        context=source_review_context(row) if row['origin']=='imported' else None
        if context:
            context['dialogue_review']=saved_review(connection,row,context)
            context['dialogue_questions']=[dict(key=key,question=question) for key,question in DIALOGUE_QUESTIONS]
    if not context:abort(404,'This source is outside the training/validation annotation queue.')
    return jsonify(context)


@app.get('/api/training-review/dialogue-export')
@auth
def training_dialogue_export():
    with db() as connection:rows=export_dialogues(connection,session['user_id'])
    if not rows:return error('Save all four answers and finish the matching visible-event or normal-driving review.',409)
    return app.response_class(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows),
        mimetype='application/x-ndjson',headers={'Content-Disposition':'attachment; filename=SHAHEEN_Reviewed_Dialogues.jsonl'})


@app.post('/api/analyses/<analysis_id>/training-dialogue')
@auth
def save_training_dialogue(analysis_id):
    data=body()
    with db() as connection:
        row=get_analysis(connection,analysis_id)
        context=source_review_context(row) if row['origin']=='imported' else None
        if not context:abort(404,'This source is outside the training/validation annotation queue.')
        if row['status']!='completed':return error('Finish the analysis before reviewing its answers.',409)
        try:answers=normalize_answers(data)
        except ValueError as exc:return error(str(exc),422)
        events=[dict(event) for event in connection.execute(
            "SELECT * FROM detections WHERE analysis_id=? AND source='reviewer'",(analysis_id,))]
        connection.execute('''INSERT INTO dialogue_reviews
            (analysis_id,source_video_sha256,review_sha256,schema_version,answers,reviewed_by_user_id,reviewed_at)
            VALUES(?,?,?,?,?,?,?) ON CONFLICT(analysis_id) DO UPDATE SET
            source_video_sha256=excluded.source_video_sha256,review_sha256=excluded.review_sha256,
            schema_version=excluded.schema_version,answers=excluded.answers,
            reviewed_by_user_id=excluded.reviewed_by_user_id,reviewed_at=excluded.reviewed_at''',
            (analysis_id,context['source_video_sha256'],review_fingerprint(row,events),DIALOGUE_SCHEMA,
             dump(answers),session['user_id'],now()))
        value=saved_review(connection,row,context)
    return jsonify(ok=True,dialogue_review=value)


@app.get('/model-evaluation/sama-8b-shaheen/<filename>')
@auth
def model_evaluation(filename):
    if session['user_id']!=1:abort(403)
    allowed={'evaluation.html','validation_and_test.png','category_confusion.png',
        'validation_and_test.svg','category_confusion.svg','base_confusion.csv','adapted_confusion.csv'}
    if filename not in allowed:abort(404)
    path=SDP/'SDP-sama/multiturn_8b_v3'/filename
    if not path.is_file():abort(404)
    return send_file(path,conditional=True,as_attachment=filename.endswith('.csv'))


@app.get('/model-evaluation/overview')
@auth
def model_evaluation_overview():
    return render_template('evaluation.html',evaluation=evaluation_summary())


@app.get('/model-evaluation/shoulder-multiturn/report.html',defaults={'study':'shoulder_multiturn_8b_v1'})
@app.get('/model-evaluation/camera-paired-shoulders/report.html',defaults={'study':'shoulder_camera_pairs_8b_v2'},endpoint='camera_paired_report')
@app.get('/model-evaluation/road-edge-localization/report.html',defaults={'study':'road_edge_localization_8b_v1'},endpoint='road_edge_report')
@app.get('/model-evaluation/shoulder-pass-motion/report.html',defaults={'study':'shoulder_pass_motion_v3'},endpoint='shoulder_motion_report')
@app.get('/model-evaluation/shoulder-pass-regions/report.html',defaults={'study':'shoulder_pass_multiregion_v2'},endpoint='shoulder_regions_report')
@app.get('/model-evaluation/shoulder-pass-geometry/report.html',defaults={'study':'shoulder_pass_geometry_v1'},endpoint='shoulder_geometry_report')
@auth
def shoulder_multiturn_report(study):
    if session['user_id']!=1:abort(403)
    folder=SDP/'SDP-sama'/study
    if not (folder/'results.json').is_file() or not (folder/'report.html').is_file():abort(404)
    return send_file(folder/'report.html',conditional=True)


@app.get('/model-evaluation/sama-8b-shaheen-v8/<filename>')
@auth
def model_evaluation_v8(filename):
    if session['user_id']!=1:abort(403)
    if filename!='evaluation.html':abort(404)
    path=SDP/'SDP-sama/multiturn_8b_v8/evaluation.html'
    if not path.is_file():abort(404)
    return send_file(path,conditional=True)


@app.get('/model-evaluation/all-examples-v6-v8/<filename>')
@auth
def model_evaluation_all_examples(filename):
    if session['user_id']!=1:abort(403)
    if filename not in {'report.html','predictions.csv','filter.js'}:abort(404)
    path=SDP/'SDP-sama/all_examples_8b_v8'/filename
    if not path.is_file():abort(404)
    return send_file(path,conditional=True,as_attachment=filename.endswith('.csv'))


@app.get('/model-evaluation/sama-8b-shaheen-v4/<path:filename>')
@auth
def model_evaluation_v4(filename):
    if session['user_id']!=1:abort(403)
    allowed={'evaluation.html'}|{'development_evaluation/frames/'+name+'.jpg'
        for name in ['1.4','4.16','5.1','7.14','18.1','19.4']}
    if filename not in allowed:abort(404)
    path=SDP/'SDP-sama/multiturn_8b_v4'/filename
    if not path.is_file():abort(404)
    return send_file(path,conditional=True)


def date_limits(query, params, column):
    start, end = request.args.get('start'), request.args.get('end')
    if start and end and start > end:
        raise ValueError('Start date must not be after end date.')
    for value, operator, plus in [(start, '>=', 0), (end, '<', 1)]:
        if value:
            try:
                timestamp = datetime.strptime(value, '%Y-%m-%d').replace(tzinfo=ZoneInfo('Asia/Dubai')) + timedelta(days=plus)
            except ValueError:
                raise ValueError('Use a valid calendar date.')
            query.append(column + operator + '?')
            params.append(timestamp.astimezone(timezone.utc).isoformat())


@app.get('/api/analyses')
@auth
def analyses():
    filters, params = ['a.user_id=?'], [session['user_id']]
    q = request.args.get('q', '').strip()[:200]
    if q:
        filters.append('(a.filename LIKE ? OR a.id LIKE ?)'); params += ['%' + q + '%']*2
    if request.args.get('status') in ['processing', 'completed', 'failed']:
        filters.append('a.status=?'); params.append(request.args['status'])
    if request.args.get('finding') in ['potential', 'none', 'unclassified']:
        filters.append('a.finding=?'); params.append(request.args['finding'])
    if request.args.get('class_id'):
        filters.append('EXISTS(SELECT 1 FROM detections d WHERE d.analysis_id=a.id AND d.class_id=?)'); params.append(request.args['class_id'])
    if request.args.get('model') in MODELS:
        filters.append("COALESCE(json_extract(a.record,'$.model_key'),'sama-4b')=?")
        params.append(request.args['model'])
    date_limits(filters, params, 'a.created_at')
    page = max(1, min(100000, request.args.get('page', 1, type=int)))
    direction = 'ASC' if request.args.get('sort') == 'oldest' else 'DESC'
    with db() as connection:
        where = ' AND '.join(filters)
        total = connection.execute('SELECT COUNT(*) FROM analyses a WHERE ' + where, params).fetchone()[0]
        rows = connection.execute('SELECT a.* FROM analyses a WHERE ' + where + f' ORDER BY a.created_at {direction},a.id {direction} LIMIT 10 OFFSET ?', (*params, (page - 1)*10)).fetchall()
        return jsonify(items=[serialize_analysis(connection, r) for r in rows], total=total, page=page, page_size=10)


@app.get('/api/analyses/<analysis_id>')
@auth
def analysis(analysis_id):
    with db() as connection:
        return jsonify(serialize_analysis(connection, get_analysis(connection, analysis_id), True))


@app.get('/api/completed')
@auth
def completed_choices():
    with db() as connection:
        rows = connection.execute("SELECT a.*,(SELECT COUNT(*) FROM detections d WHERE d.analysis_id=a.id) AS event_count FROM analyses a WHERE a.user_id=? AND a.status='completed' ORDER BY a.created_at DESC,a.id DESC", (session['user_id'],)).fetchall()
    return jsonify(items=[dict(id=r['id'],filename=r['filename'],finding=r['finding'],model=json.loads(r['record']).get('model'),
        duration=json.loads(r['record']).get('duration'),created_at=r['created_at'],completed_at=r['completed_at'],
        has_detections=bool(r['event_count'])) for r in rows])


@app.post('/api/upload')
@auth
def upload():
    key = request.form.get('model', 'sama-4b')
    experimental_test=request.form.get('experimental_test')=='1' and is_adapted(key)
    require_model(key,allow_experimental_test=experimental_test)
    file = request.files.get('video')
    if not file or not file.filename:
        return error('Choose a video first.', 422)
    filename = file.filename.replace('\\', '/').split('/')[-1][:240]
    suffix = Path(filename).suffix.lower()
    if suffix not in ['.mp4', '.mov', '.avi']:
        return error('Choose an MP4, MOV, or AVI video.', 422)
    analysis_id = ident('AN')
    directory = DATA / 'uploads' / analysis_id
    directory.mkdir(mode=0o700)
    source = directory / ('source' + suffix)
    size = 0
    with source.open('wb') as stream:
        while chunk := file.stream.read(1024**2):
            size += len(chunk)
            if size > MAX_BYTES:
                source.unlink(missing_ok=True)
                return error('File exceeds the 200 MB limit.', 413)
            stream.write(chunk)
    if not size:
        return error('The selected file is empty.', 422)
    spec = dict(source=str(source), max_frames=3600, max_duration=120,
        thumbnail=str(directory / 'thumbnail.jpg'), result=str(directory / 'probe.json'))
    config = directory / 'probe-input.json'; config.write_text(dump(spec))
    process = subprocess.run(['/usr/bin/nice', '-n', '19', PYTHON, str(HERE / 'media_tools.py'), 'probe', str(config)],
        capture_output=True, text=True, timeout=90, env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1'))
    result = json.loads(Path(spec['result']).read_text()) if Path(spec['result']).exists() else {}
    if process.returncode or result.get('error'):
        source.unlink(missing_ok=True)
        return error(result.get('error') or 'The video could not be decoded.', 422)
    instruction = request.form.get('instruction', '').strip()[:2000]
    target = request.form.get('target', '').strip()[:200]
    record = result | dict(size_bytes=size, instruction=instruction, target=target,
        model_key=key, model=MODELS[key]['label'] + ' / NF4 language model', model_fine_tuned=is_adapted(key),
        experimental_test=experimental_test,adapter_sha256=adapter_release(key).get('adapter_sha256') if is_adapted(key) else None,
        evidence_source=None)
    setup=shoulder_camera_setup(source)
    if setup:record['shoulder_camera_calibration']=setup
    with db() as connection:
        connection.execute('INSERT INTO analyses(id,user_id,filename,source_path,created_at,status,record,origin) VALUES(?,?,?,?,?,?,?,?)',
            (analysis_id, session['user_id'], filename, str(source), now(), 'processing', dump(record), 'upload'))
        connection.execute('INSERT INTO messages(analysis_id,role,content,created_at) VALUES(?,?,?,?)',
            (analysis_id, 'user', instruction or 'Please analyze this video.', now()))
        job_id = enqueue(connection, session['user_id'], analysis_id, 'analysis', dict(question=instruction, target=target))
    return jsonify(analysis_id=analysis_id, job_id=job_id), 202


@app.post('/api/analyses/<analysis_id>/retry')
@auth
def retry(analysis_id):
    with db() as connection:
        row = get_analysis(connection, analysis_id)
        if row['status'] != 'failed':
            return error('Only a failed analysis can be retried.', 409)
        if not Path(row['source_path']).is_file():
            return error('The original video is unavailable. Upload it again.', 409)
        record = json.loads(row['record'])
        require_model(model_key(record),allow_experimental_test=record.get('experimental_test',False))
        connection.execute("UPDATE analyses SET status='processing',error=NULL WHERE id=?", (analysis_id,))
        job_id = enqueue(connection, session['user_id'], analysis_id, 'analysis', dict(question=record.get('instruction', ''), target=record.get('target', '')))
    return jsonify(job_id=job_id), 202


def shoulder_chat_window(connection,analysis_id,selection,record):
    if (not isinstance(selection,dict) or not isinstance(selection.get('job_id'),str)
            or any(type(selection.get(k))!=int or selection[k]<0 for k in ('region','event'))):
        raise ValueError('Select a saved shoulder sequence.')
    job=connection.execute("SELECT id,result,payload FROM jobs WHERE id=? AND analysis_id=? AND user_id=? AND kind='shoulder' AND status='completed'",
        (selection['job_id'],analysis_id,session['user_id'])).fetchone()
    if not job:raise ValueError('This shoulder sequence is unavailable for this video.')
    ri,ei=selection['region'],selection['event']
    regions=json.loads(job['result']).get('regions',[])
    if ri>=len(regions) or ei>=len(regions[ri].get('examples',[])):
        raise ValueError('The selected region or sequence is unavailable.')
    event=regions[ri]['examples'][ei]
    if 'actor' not in event or not 0<=event['first']<=event['evidence']<=event['last']<record['frame_count']:
        raise ValueError('This region has no tracked sequence to ask about.')
    window=dict(source='shoulder_geometry',job_id=job['id'],region=ri,event=ei,
                first=event['first'],last=event['last'],key_frame=event['evidence'])
    from shoulder_context import observations
    camera=json.loads(job['payload'])['calibration']
    return window,observations(event,regions[ri],camera.get('regions',[camera])[ri])


@app.post('/api/analyses/<analysis_id>/chat')
@auth
def chat(analysis_id):
    data = body(); question = str(data.get('question', '')).strip()
    mode=data.get('answer_mode','model')
    if mode not in ('model','supplied_reference'):
        return error('Choose SHAHEEN AI or Case record.',422)
    if not 1 <= len(question) <= 2000:
        return error('Enter a question of up to 2,000 characters.', 422)
    with db() as connection:
        row = get_analysis(connection, analysis_id)
        if row['status'] != 'completed':
            return error('Wait for the analysis to complete before asking a question.', 409)
        if connection.execute("SELECT 1 FROM jobs WHERE analysis_id=? AND status IN ('queued','running')", (analysis_id,)).fetchone():
            return error('An operation is already running for this video.', 409)
        detection = connection.execute('SELECT * FROM detections WHERE id=? AND analysis_id=?', (data.get('detection_id'), analysis_id)).fetchone()
        if data.get('detection_id') and not detection:
            return error('The selected detection is unavailable for this analysis.',404)
        record=json.loads(row['record'])
        window=None;measurements=None
        if 'shoulder_sequence' in data:
            if mode!='model' or data.get('detection_id') or data.get('object_id') is not None:
                return error('Choose one evidence source for the model question.',422)
            try:
                window,measurements=shoulder_chat_window(connection,analysis_id,data['shoulder_sequence'],record)
                if measurements['kind']=='shoulder' and measurements.get('peer') is not None:
                    window['explicit_selection']=True
            except ValueError as exc:return error(str(exc),422)
        events = [] if window else connection.execute("SELECT * FROM detections WHERE analysis_id=? AND source='reviewer'", (analysis_id,)).fetchall()
        if not detection and len(events)>1:
            previous=connection.execute("SELECT detection_id FROM messages WHERE analysis_id=? AND role='assistant' AND detection_id IS NOT NULL ORDER BY id DESC LIMIT 1",(analysis_id,)).fetchone()
            if previous:detection=next((event for event in events if event['id']==previous['detection_id']),None)
        if not detection and len(events)==1:detection=events[0]
        object_id = data.get('object_id')
        user=connection.execute('SELECT language FROM users WHERE id=?',(session['user_id'],)).fetchone()
        if mode=='supplied_reference':
            reference=reference_for_source(row['source_path'])
            if not reference.get('available'):
                return error('No case record matches this file.',409)
            response=reference_answer(reference,question,arabic=user['language']=='ar')
            connection.execute('INSERT INTO messages(analysis_id,role,content,created_at) VALUES(?,?,?,?)',
                (analysis_id,'user',question,now()))
            connection.execute('INSERT INTO messages(analysis_id,role,content,created_at,answer_source,generation) VALUES(?,?,?,?,?,?)',
                (analysis_id,'assistant',response['answer'],now(),response['answer_source'],dump(response['lookup'])))
            return jsonify(response)
        if object_id is not None and object_id not in record.get('tracks', []):
            return error('Select an available mask track.', 422)
        assist=window is not None and data.get('use_track_measurements') is True
        if window is None and detection is None and not events and object_id is None and row['finding']!='none':
            from shoulder_context import passing_sequence_for_question
            from shoulder_followup import previous_visual_sequence, visual_reference
            # Referents must resolve to their own preceding turn, even when a
            # different saved job or event is now available for this camera.
            if visual_reference(question):
                previous=previous_visual_sequence(connection,analysis_id,session['user_id'])
                if previous:
                    selection,used_measurements,explicit=previous
                    window,measurements=shoulder_chat_window(connection,analysis_id,selection,record)
                    if explicit:window['explicit_selection']=True
                    assist=data.get('use_track_measurements',used_measurements) is True
            else:
                selected_episode=passing_sequence_for_question(connection,analysis_id,session['user_id'],question)
                if selected_episode:
                    window,measurements=shoulder_chat_window(connection,analysis_id,selected_episode,record)
                    assist=data.get('use_track_measurements',True) is True
        connection.execute('INSERT INTO messages(analysis_id,role,content,detection_id,created_at) VALUES(?,?,?,?,?)',
            (analysis_id, 'user', question, detection['id'] if detection else None, now()))
        user=connection.execute('SELECT language FROM users WHERE id=?',(session['user_id'],)).fetchone()
        response=grounded_answer(connection,dict(row),record,question,detection,events,arabic=user['language']=='ar')
        if response:
            connection.execute('INSERT INTO messages(analysis_id,role,content,detection_id,created_at,answer_source) VALUES(?,?,?,?,?,?)',
                (analysis_id, 'assistant', response['answer'], response.get('detection_id'), now(),response['answer_source']))
            return jsonify(response)
        job_id = enqueue(connection, session['user_id'], analysis_id, 'chat', dict(question=question,
            object_id=object_id, detection_id=detection['id'] if detection else None,
            catalog_query=penalty_question(question),language=user['language'],**({'visual_window':window} if window else {}),
            **({'track_measurements':measurements} if assist else {})))
    return jsonify(job_id=job_id,response_mode='sama_model'), 202


@app.post('/api/analyses/<analysis_id>/review')
@auth
def review(analysis_id):
    data = body(); finding = data.get('finding')
    if finding not in ['potential', 'none', 'unclassified']:
        return error('Choose a valid review result.', 422)
    with db() as connection:
        row = get_analysis(connection, analysis_id); record = json.loads(row['record'])
        if row['status'] != 'completed':
            return error('Only a completed analysis can be reviewed.', 409)
        if finding == 'potential':
            rule = connection.execute('SELECT * FROM rules WHERE id=?', (data.get('class_id'),)).fetchone()
            explanation = str(data.get('explanation', '')).strip()
            if not rule or not explanation:
                return error('Select a category and enter the observed evidence.', 422)
            if rule['id'] in ['SDP-18','SDP-19','SDP-20']:
                return error('Choose No potential violations detected for a normal-driving category.',422)
            evidence_basis=data.get('evidence_basis') or 'unknown'
            source_reference=str(data.get('source_reference') or '').strip()
            if evidence_basis not in EVIDENCE_BASES or len(source_reference)>2000:
                return error('Choose a valid evidence basis and a source reference of at most 2,000 characters.',422)
            if evidence_basis=='source_report' and not source_reference:
                return error('Cite the report, caption, or other source supporting this annotation.',422)
            if evidence_basis!='source_report':source_reference=''
            def frame_value(key):
                value = data.get(key)
                if value in [None, '']:
                    return None
                try:
                    integer = int(value)
                    if isinstance(value, bool) or float(value) != integer or not 0 <= integer < record['frame_count']:
                        raise ValueError()
                    return integer
                except (ValueError, TypeError, OverflowError):
                    raise ValueError('Frame numbers must be whole numbers within this video.')
            first, last, key = (frame_value(k) for k in ['start_frame', 'end_frame', 'key_frame'])
            start, end = data.get('start_time'), data.get('end_time')
            if (first is None) != (last is None):
                return error('Mark both event start and end frames, or leave both empty.', 422)
            if first is not None:
                if last < first:
                    return error('The end frame must be at or after the start frame.', 422)
                start, end = first / record['fps'], (last+1) / record['fps']
            if (start is None) != (end is None):
                return error('Provide both interval endpoints or leave both empty.', 422)
            if start is not None:
                try:
                    start, end = float(start), float(end)
                except (ValueError, TypeError):
                    return error('Enter numeric event times.', 422)
                if not 0 <= start < end <= record['duration']:
                    return error('Event times must lie within the video and end after they start.', 422)
                if first is None:
                    first, last = math.floor(start*record['fps']), min(record['frame_count']-1, math.ceil(end*record['fps'])-1)
                if key is not None and not first <= key <= last:
                    return error('The evidence frame must be inside the marked event interval.', 422)
            object_id = data.get('object_id')
            if object_id is not None and object_id not in record.get('tracks', []):
                return error('Choose an available track or leave it unspecified.', 422)
            detection_id=data.get('detection_id')
            if detection_id:
                existing=connection.execute("SELECT id FROM detections WHERE id=? AND analysis_id=? AND source='reviewer'",(detection_id,analysis_id)).fetchone()
                if not existing:return error('This reviewer marking is unavailable for this analysis.',404)
                connection.execute('UPDATE detections SET class_id=?,explanation=?,start_time=?,end_time=?,object_id=?,created_at=?,start_frame=?,end_frame=?,key_frame=?,evidence_basis=?,source_reference=? WHERE id=?',
                    (rule['id'],explanation[:4000],start,end,object_id,now(),first,last,key,evidence_basis,source_reference,detection_id))
            else:
                detection_id = ident('DET')
                connection.execute('INSERT INTO detections(id,analysis_id,class_id,explanation,start_time,end_time,object_id,source,created_at,start_frame,end_frame,key_frame,evidence_basis,source_reference) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (detection_id, analysis_id, rule['id'], explanation[:4000], start, end, object_id, 'reviewer', now(), first, last, key,evidence_basis,source_reference))
        else:
            detection_id = None
            if finding=='none' and data.get('class_id') and data['class_id'] not in ['SDP-18','SDP-19','SDP-20']:
                return error('Select a normal-driving category or leave the category unconfirmed.',422)
            connection.execute('DELETE FROM detections WHERE analysis_id=?', (analysis_id,))
        reviewed_class=data.get('class_id') if finding!='unclassified' else None
        connection.execute('UPDATE analyses SET finding=?,reviewed_class_id=?,reviewed_at=?,revision=revision+1 WHERE id=?',
            (finding,reviewed_class,now() if finding!='unclassified' else None,analysis_id))
    return jsonify(ok=True, detection_id=detection_id)


@app.get('/api/rules')
@auth
def rules():
    q = '%' + request.args.get('q', '').strip()[:200] + '%'
    with db() as connection:
        items = [dict(r) for r in connection.execute('SELECT * FROM rules WHERE name_en LIKE ? OR name_ar LIKE ? OR aliases LIKE ? ORDER BY id', (q, q, q))]
        catalog = catalog_status(connection)
    return jsonify(items=items, verified_regulation_dataset_available=False, penalty_dataset_available=catalog['available'], catalog=catalog)


@app.get('/api/rules/<rule_id>')
@auth
def rule_detail(rule_id):
    with db() as connection:
        row = connection.execute('SELECT * FROM rules WHERE id=?', (rule_id,)).fetchone()
        if not row:
            abort(404)
        value = dict(row)
        example = owned_analysis(connection, row['example_id'], session['user_id'])
        value['example'] = serialize_analysis(connection, example) if example else None
        value['related'] = [dict(r) for r in connection.execute('SELECT * FROM rules WHERE id<>? ORDER BY id LIMIT 3', (rule_id,))]
        return jsonify(value)


def media_flags(row, data):
    record = json.loads(row['record'])
    flags = {key: bool(data.get(key, False)) for key in ['masks', 'boxes', 'ids', 'labels']}
    value = data.get('object_id')
    if value not in [None, '']:
        try:
            value = int(value)
        except (ValueError, TypeError):
            raise ValueError('Invalid track.')
        if value not in record.get('tracks', []):
            raise ValueError('This mask track is unavailable.')
        flags['object_id'] = value
    return flags


def frame_path(connection, row, frame, flags):
    record = json.loads(row['record'])
    if not 0 <= frame < record['frame_count']:
        raise ValueError('Frame is outside this video.')
    key = hashlib.sha256(dump([row['id'], row['revision'], frame, flags]).encode()).hexdigest()
    target = DATA / 'cache' / (key + '.jpg')
    if not target.exists():
        events = [dict(r) for r in connection.execute('SELECT * FROM detections WHERE analysis_id=?', (row['id'],))]
        spec = dict(source=row['source_path'], frame=frame, record=record, flags=flags,
            detections=events, destination=str(target), result=str(DATA / 'cache' / (key + '.json')))
        config = DATA / 'cache' / (key + '-input.json'); config.write_text(dump(spec))
        process = subprocess.run(['/usr/bin/nice', '-n', '19', PYTHON, str(HERE / 'media_tools.py'), 'frame', str(config)],
            capture_output=True, timeout=60, env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1'))
        if process.returncode or not target.exists():
            raise ValueError('This evidence frame is unavailable. Other analysis details are still saved.')
    return target


@app.get('/media/<analysis_id>/<kind>')
@auth
def media(analysis_id, kind):
    with db() as connection:
        row = get_analysis(connection, analysis_id); record = json.loads(row['record'])
        if kind == 'frame':
            flags = media_flags(row, {k: request.args.get(k) == '1' for k in ['masks', 'boxes', 'ids', 'labels']} | {'object_id': request.args.get('object_id')})
            path = frame_path(connection, row, request.args.get('frame', 0, type=int), flags)
        elif kind == 'thumbnail':
            path = Path(record['thumbnail']) if record.get('thumbnail') else frame_path(connection, row, 0, {})
        elif kind == 'source':
            path = Path(row['source_path'])
        elif kind == 'video':
            path = Path(record.get('preview_path') or row['source_path'])
        elif kind == 'overlay' and record.get('overlay_path'):
            path = Path(record['overlay_path'])
        else:
            abort(404, 'This media output is unavailable.')
    if not path.is_file():
        abort(404, 'The saved media file is unavailable.')
    return send_file(path, conditional=True, as_attachment=request.args.get('download') == '1',
        download_name=row['filename'] if kind == 'source' else path.name)


def shoulder_camera_setup(source):
    entries=read_json(SDP/'SDP-sama/shoulder_pass_multiregion_v2/calibrations.json') or read_json(SDP/'SDP-sama/shoulder_pass_geometry_v1/calibrations.json') or {}
    source=Path(source)
    known=entries.get(str(source.resolve()))
    if not source.is_file() or not entries:
        return None
    with source.open('rb') as handle:
        sha=hashlib.file_digest(handle,'sha256').hexdigest()
    if known and known['sha']==sha:
        return known['calibration']
    return next((entry['calibration'] for entry in entries.values() if entry['sha']==sha),None)


@app.get('/analyses/<analysis_id>/shoulder')
@auth
def shoulder_page(analysis_id):
    with db() as connection:
        record=get_analysis(connection,analysis_id)
        previous=connection.execute("SELECT * FROM jobs WHERE analysis_id=? AND user_id=? AND kind='shoulder' ORDER BY created_at DESC LIMIT 1",(analysis_id,session['user_id'])).fetchone()
        finished=connection.execute("SELECT id,result FROM jobs WHERE analysis_id=? AND user_id=? AND kind='shoulder' AND status='completed' ORDER BY created_at DESC LIMIT 1",(analysis_id,session['user_id'])).fetchone()
    preset=shoulder_camera_setup(record['source_path'])
    calibration=json.loads(previous['payload'])['calibration'] if previous else preset
    return render_template('shoulder.html',analysis_id=analysis_id,filename=record['filename'],
        previous=dict(previous) if previous else None,calibration=calibration,preset=preset,
        result=json.loads(finished['result']) if finished else None,result_job=finished['id'] if finished else None)


@app.post('/api/analyses/<analysis_id>/shoulder')
@auth
def shoulder_inspect(analysis_id):
    with db() as connection:
        get_analysis(connection,analysis_id)
    value=body()
    if not isinstance(value,dict):return error('Enter a shoulder calibration.',422)
    if 'regions' in value:
        calibration={'regions':value['regions']}
    else:
        calibration={key:value.get(key) for key in ('side','direction','edge','outer')}
    if len(dump(calibration))>65536:
        return error('The region calibration is too large.',422)
    validated=subprocess.run([PYTHON,str(HERE.parent/'scripts/sdp/shaheen_shoulder_worker.py'),'check'],
        input=dump(calibration),text=True,capture_output=True,timeout=20,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1'))
    if validated.returncode:
        return error(validated.stdout.strip() or 'Unable to validate shoulder calibration.',422)
    with db() as connection:
        connection.execute('BEGIN IMMEDIATE')
        get_analysis(connection,analysis_id)
        current=connection.execute("SELECT id FROM jobs WHERE user_id=? AND analysis_id=? AND kind='shoulder' AND status IN ('queued','running')",
            (session['user_id'],analysis_id)).fetchone()
        if current:return error('A shoulder check for this video is already in progress.',409)
        job_id=enqueue(connection,session['user_id'],analysis_id,'shoulder',dict(calibration=calibration))
    return jsonify(job_id=job_id),202


@app.get('/analyses/<analysis_id>/shoulder/<job_id>/frame/<int:frame>')
@auth
def shoulder_evidence(analysis_id,job_id,frame):
    with db() as connection:
        get_analysis(connection,analysis_id)
        job=connection.execute("SELECT result FROM jobs WHERE id=? AND user_id=? AND analysis_id=? AND kind='shoulder' AND status='completed'",
            (job_id,session['user_id'],analysis_id)).fetchone()
    if not job or frame not in json.loads(job['result']).get('images',[]):abort(404)
    path=DATA/'jobs'/job_id/f'evidence-{frame}.jpg'
    if not path.is_file():abort(404)
    return send_file(path,conditional=True)


@app.get('/analyses/<analysis_id>/shoulder/<job_id>/region/<int:region>/event/<int:event>/frame/<int:frame>')
@auth
def shoulder_region_evidence(analysis_id,job_id,region,event,frame):
    with db() as connection:
        get_analysis(connection,analysis_id)
        job=connection.execute("SELECT result FROM jobs WHERE id=? AND user_id=? AND analysis_id=? AND kind='shoulder' AND status='completed'",
            (job_id,session['user_id'],analysis_id)).fetchone()
    if not job:abort(404)
    regions=json.loads(job['result']).get('regions',[])
    if region>=len(regions):abort(404)
    items=regions[region].get('examples',[])
    if event>=len(items) or frame not in items[event]['images']:abort(404)
    path=DATA/'jobs'/job_id/f'region-{region}-event-{event}-frame-{frame}.jpg'
    if not path.is_file():abort(404)
    return send_file(path,conditional=True)


@app.post('/api/analyses/<analysis_id>/preview')
@auth
def preview(analysis_id):
    with db() as connection:
        row = get_analysis(connection, analysis_id)
        flags = media_flags(row, body())
        key = hashlib.sha256(dump([analysis_id, row['revision'], flags]).encode()).hexdigest()[:32]
        path = DATA / 'cache' / (key + '.mp4')
        if path.exists():
            return jsonify(url=f'/media-preview/{analysis_id}/{key}')
        pending = connection.execute("SELECT id FROM jobs WHERE analysis_id=? AND kind='preview' AND status IN ('queued','running') AND payload=?",
            (analysis_id, dump(dict(destination=str(path), flags=flags)))).fetchone()
        job_id = pending['id'] if pending else enqueue(connection, session['user_id'], analysis_id, 'preview', dict(destination=str(path), flags=flags))
    return jsonify(job_id=job_id, url=f'/media-preview/{analysis_id}/{key}'), 202


@app.get('/media-preview/<analysis_id>/<key>')
@auth
def preview_file(analysis_id, key):
    with db() as connection:
        get_analysis(connection, analysis_id)
        if not re.fullmatch('[a-f0-9]{32}', key):
            abort(404)
        path = DATA / 'cache' / (key + '.mp4')
        # Cache IDs are also bound to an owned analysis through the recorded job.
        if not connection.execute("SELECT 1 FROM jobs WHERE user_id=? AND analysis_id=? AND kind='preview' AND payload LIKE ?", (session['user_id'], analysis_id, '%' + key + '.mp4%')).fetchone():
            abort(404)
    if not path.exists():
        abort(404, 'The preview is not ready.')
    return send_file(path, conditional=True)


@app.get('/api/jobs/<job_id>')
@auth
def job_detail(job_id):
    with db() as connection:
        row = connection.execute('SELECT id,analysis_id,kind,status,stage,error,result FROM jobs WHERE id=? AND user_id=?', (job_id, session['user_id'])).fetchone()
    if not row:
        abort(404)
    result = dict(row)
    details = json.loads(result.pop('result') or '{}')
    result['progress'] = {k: details[k] for k in ['frames_done', 'frames_total'] if k in details}
    if result['kind']=='chat' and result['status']=='completed':
        from chat_policy import answer_for_display
        result['answer']=answer_for_display(details.get('answer',''),'assistant',details.get('answer_source'),details.get('generation'))
    return jsonify(result)


@app.post('/api/jobs/<job_id>/cancel')
@auth
def cancel_job(job_id):
    with db() as connection:
        if not connection.execute("SELECT 1 FROM jobs WHERE id=? AND user_id=? AND status IN ('queued','running')", (job_id, session['user_id'])).fetchone():
            return error('This operation is no longer active.', 409)
        connection.execute('UPDATE jobs SET cancel_requested=1 WHERE id=?', (job_id,))
    return jsonify(ok=True)


@app.get('/api/analyses/<analysis_id>/export')
@auth
def export_analysis(analysis_id):
    with db() as connection:
        value = serialize_analysis(connection, get_analysis(connection, analysis_id), True)
    response = jsonify(value)
    response.headers['Content-Disposition'] = f'attachment; filename="SHAHEEN_Analysis_{analysis_id}.json"'
    return response


@app.patch('/api/profile')
@auth
def profile():
    data = body(); name = str(data.get('name', '')).strip(); email = str(data.get('email', '')).strip().lower()
    if not 2 <= len(name) <= 100 or not re.fullmatch(r'[^\s@]+@[^\s@]+\.[^\s@]+', email):
        return error('Enter a full name and valid email.', 422)
    with db() as connection:
        if connection.execute('SELECT 1 FROM users WHERE email=? AND id<>?', (email, session['user_id'])).fetchone():
            return error('This email is already registered.', 409)
        connection.execute('UPDATE users SET name=?,email=?,organization=? WHERE id=?',
            (name, email, str(data.get('organization', ''))[:200], session['user_id']))
        user = connection.execute('SELECT * FROM users WHERE id=?', (session['user_id'],)).fetchone()
    return jsonify(user=user_json(user))


@app.post('/api/password')
@auth
def password():
    data = body()
    with db() as connection:
        user = connection.execute('SELECT * FROM users WHERE id=?', (session['user_id'],)).fetchone()
        if not check_password_hash(user['password_hash'], str(data.get('current', ''))):
            return error('The current password is incorrect.', 422, dict(current='Current password is incorrect.'))
        if password_errors(str(data.get('password', ''))) or data.get('password') != data.get('confirm'):
            return error('Use a valid new password and matching confirmation.', 422)
        connection.execute('UPDATE users SET password_hash=? WHERE id=?', (generate_password_hash(data['password']), user['id']))
    return jsonify(message='Password changed.')


@app.patch('/api/preferences')
@auth
def preferences():
    data = body()
    with db() as connection:
        if 'language' in data:
            if data['language'] not in ['en', 'ar']:
                return error('Choose English or Arabic.', 422)
            connection.execute('UPDATE users SET language=? WHERE id=?', (data['language'], session['user_id']))
        if 'notifications' in data:
            values = {k: bool(data['notifications'].get(k, False)) for k in ['analysis_completed', 'analysis_failed', 'report_ready', 'announcements']}
            connection.execute('UPDATE users SET preferences=? WHERE id=?', (dump(values), session['user_id']))
        user = connection.execute('SELECT * FROM users WHERE id=?', (session['user_id'],)).fetchone()
    return jsonify(user=user_json(user))


@app.get('/api/notifications')
@auth
def notifications():
    with db() as connection:
        return jsonify(items=[dict(r) for r in connection.execute('SELECT * FROM notifications WHERE user_id=? ORDER BY id DESC LIMIT 40', (session['user_id'],))])


@app.post('/api/notifications/read')
@auth
def notifications_read():
    with db() as connection:
        connection.execute('UPDATE notifications SET read=1 WHERE user_id=?', (session['user_id'],))
    return jsonify(ok=True)


def display_date(timestamp):
    return datetime.fromisoformat(timestamp).astimezone(ZoneInfo('Asia/Dubai')).strftime('%d %b %Y, %H:%M GST')


@app.get('/api/reports')
@auth
def reports():
    filters, params = ['r.user_id=?'], [session['user_id']]
    q = request.args.get('q', '').strip()[:200]
    if q:
        filters.append('(r.id LIKE ? OR a.filename LIKE ?)'); params += ['%' + q + '%']*2
    date_limits(filters, params, 'r.created_at')
    page = max(1, request.args.get('page', 1, type=int))
    with db() as connection:
        all_rows = connection.execute('SELECT r.* FROM reports r JOIN analyses a ON a.id=r.analysis_id WHERE ' + ' AND '.join(filters) + ' ORDER BY r.created_at DESC', params).fetchall()
        saved = connection.execute('SELECT created_at,snapshot FROM reports WHERE user_id=? ORDER BY created_at DESC', (session['user_id'],)).fetchall()
    values = []
    for row in all_rows:
        snapshot = json.loads(row['snapshot']); analysis = snapshot['analysis']
        if request.args.get('finding') and analysis['finding'] != request.args['finding']:
            continue
        if request.args.get('class_id') and not any(d['class_id'] == request.args['class_id'] for d in analysis['detections']):
            continue
        values.append(dict(id=row['id'], analysis_id=row['analysis_id'], created_at=row['created_at'],
            filename=analysis['filename'], finding=analysis['finding'], detections=analysis['detections']))
    findings = [json.loads(r['snapshot'])['analysis']['finding'] for r in saved]
    return jsonify(items=values[(page-1)*10:page*10], total=len(values), page=page, page_size=10,
        stats=dict(total=len(saved),potential=findings.count('potential'),none=findings.count('none'),latest=saved[0]['created_at'] if saved else None))


@app.post('/api/reports')
@auth
def generate_report():
    from pdfs import create_pdf
    data = body()
    with db() as connection:
        row = get_analysis(connection, str(data.get('analysis_id', '')))
        if row['status'] != 'completed':
            return error('Choose a completed analysis.', 422)
        analysis = serialize_analysis(connection, row, True)
        analysis['created_at_display'] = display_date(row['created_at'])
        options = {k: bool((data.get('options') or {}).get(k, True)) for k in ['visual', 'explanation', 'regulations']}
        supplied=analysis.get('supplied_reference') or {}
        if not analysis['detections'] and not (supplied.get('available') and supplied['has_violation']):
            options['regulations'] = False
        evidence = []
        if options['visual'] and analysis['has_video']:
            record = json.loads(row['record'])
            events = analysis['detections'] or [None]
            for event in events:
                points=(supplied['evidence_frames'] if event is None and supplied.get('available') else evidence_frames(record,event))
                anchor=analysis.get('visual_review_frame') if event is None else None
                if anchor:
                    points=sorted([pt for pt in points if pt['kind']!='reference_within' and pt['frame']!=anchor['frame']]+[anchor],
                                  key=lambda pt:pt['frame'])
                for point in points:
                    index = point['frame']
                    flags = dict(masks=analysis['has_masks'], boxes=False, ids=True)
                    if event and event.get('object_id') is not None:
                        flags['object_id'] = event['object_id']
                    elif point.get('kind')=='visual_review':
                        flags.update(masks=point['has_native_mask'],ids=point['has_native_mask'])
                        if point['has_native_mask']:flags['object_id']=point['track_id']
                    try:
                        path = frame_path(connection, row, index, flags)
                        evidence.append(dict(path=str(path), frame=index, timestamp=point['timestamp'],
                            detection_id=event['id'] if event else None,
                            caption=f"{point['label']} · frame {index} · {point['timestamp']:.2f} s",
                            url=f'/media/{analysis["id"]}/frame?frame={index}&masks={int(flags["masks"])}&ids={int(flags["ids"])}' +
                                ('&object_id='+str(flags['object_id']) if flags.get('object_id') is not None else '')))
                    except ValueError:
                        continue
        report_id = ident('RP'); timestamp = now()
        label = {'potential':'Potential Violations — reviewer assessment', 'none':'No potential violations detected — reviewer assessment',
                 'unclassified':'Unclassified — authorized review required'}[analysis['finding']]
        snapshot = dict(id=report_id, created_at=timestamp, created_at_display=display_date(timestamp),
            analysis=analysis, options=options, evidence=evidence, finding_label=label, note=NOTE)
        snapshot = report_presentation(snapshot)
        pdf = DATA / 'reports' / (report_id + '.pdf')
        create_pdf(snapshot, pdf)
        connection.execute('INSERT INTO reports(id,user_id,analysis_id,created_at,snapshot,pdf_path) VALUES(?,?,?,?,?,?)',
            (report_id, session['user_id'], row['id'], timestamp, dump(snapshot), str(pdf)))
        notify(connection, session['user_id'], 'report_ready', 'Report ready: ' + row['filename'], row['id'], report_id)
    return jsonify(id=report_id), 201


@app.get('/api/reports/<report_id>')
@auth
def report_detail(report_id):
    with db() as connection:
        row = connection.execute('SELECT * FROM reports WHERE id=? AND user_id=?', (report_id, session['user_id'])).fetchone()
    if not row:
        abort(404)
    value = report_presentation(json.loads(row['snapshot']))
    for evidence in value['evidence']:
        evidence.pop('path', None)
    return jsonify(value)


@app.get('/reports/<report_id>.pdf')
@auth
def report_pdf(report_id):
    with db() as connection:
        row = connection.execute('SELECT * FROM reports WHERE id=? AND user_id=?', (report_id, session['user_id'])).fetchone()
    if not row:
        abort(404)
    snapshot = json.loads(row['snapshot'])
    path = Path(row['pdf_path'])
    presented=report_presentation(snapshot)
    clean_answer=presented['analysis'].get('summary')!=snapshot['analysis'].get('summary')
    if snapshot.get('brand_version') != BRAND_VERSION or clean_answer:
        suffix=BRAND_VERSION+('.clean-answer-v1' if clean_answer else '')
        path = DATA / 'cache' / (report_id + '.' + suffix + '.pdf')
        if not path.is_file():
            from pdfs import create_pdf
            descriptor, temporary = tempfile.mkstemp(dir=DATA / 'cache', suffix='.pdf')
            os.close(descriptor)
            try:
                create_pdf(presented, temporary)
                os.replace(temporary, path)
            finally:
                Path(temporary).unlink(missing_ok=True)
    return send_file(path, as_attachment=request.args.get('inline') != '1', download_name=NAME + '_Report_' + report_id + '.pdf')


@app.get('/report-preview/<report_id>')
@auth
def report_preview(report_id):
    with db() as connection:
        row = connection.execute('SELECT * FROM reports WHERE id=? AND user_id=?', (report_id, session['user_id'])).fetchone()
    if not row:
        abort(404)
    return render_template('report.html', report=report_presentation(json.loads(row['snapshot'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8787)
    args = parser.parse_args()
    app.config['PORT'] = args.port
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    start_queue()
    try:
        app.run(host='127.0.0.1', port=args.port, debug=False, threaded=True, use_reloader=False)
    finally:
        stop_queue()
