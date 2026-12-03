"""One persistent queue; at most one GPU-1 model process and two CPU threads."""
import fcntl
import json
import os
import subprocess
import threading
import time
from pathlib import Path

from visual_sampling import reviewer_window

from store import DATA, HERE, SDP, db, dump, ident, notify, now, import_saved_results
from models import model_key, require_model
from chat_policy import model_history, penalty_question

GPU_UUID = 'GPU-9ba92468-f5ae-abef-6a6a-603681f67102'
PYTHON = str(SDP / '.envs/sama/bin/python')
STOP = threading.Event()
PROCESS_LOCK = threading.Lock()
ACTIVE_PROCESS = None


def cooling_status():
    try:
        value=json.loads((SDP/'logs/shaheen_gpu1_runtime_fans.json').read_text())
        ready=(value.get('gpu_uuid')==GPU_UUID and 0<=time.time()-value.get('updated_at',0)<15
            and value.get('mode') in ('automatic','full') and bool(value.get('fans')))
        full=ready and value['mode']=='full' and all(f.get('target')==100 for f in value['fans'])
        return dict(ready=bool(ready),full=bool(full))
    except (OSError,ValueError,TypeError):return dict(ready=False,full=False)


def validate_model_result(result,record):
    generation=result.get('generation')
    if (not isinstance(generation,dict) or generation.get('engine')!='SAMA'
            or generation.get('cached_response') is not False
            or generation.get('model_key')!=model_key(record)
            or not isinstance(generation.get('model_output'),str) or not generation['model_output'].strip()
            or result.get('answer_source') not in {'sama_model','sama_model_catalog'}
            or result.get('answer')!=generation['model_output']):
        raise ValueError('The model worker did not return a verifiable generated response.')


def enqueue(connection, user_id, analysis_id, kind, payload):
    job_id = ident('JOB')
    connection.execute('INSERT INTO jobs(id,user_id,analysis_id,kind,status,stage,payload,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)',
        (job_id, user_id, analysis_id, kind, 'queued', 'Queued', dump(payload), now(), now()))
    return job_id


def gpu_status():
    try:
        result = subprocess.run(['nvidia-smi', '-i', GPU_UUID,
            '--query-gpu=power.limit,temperature.gpu,memory.used', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=5, check=True)
        power, temperature, memory = map(float, result.stdout.strip().split(','))
        return dict(available=True, physical_gpu=1, power_limit_w=power, temperature_c=temperature, memory_mb=memory,
            cooling_ready=cooling_status()['ready'])
    except Exception:
        return dict(available=False, physical_gpu=1)


def update_job(job_id, **values):
    values['updated_at'] = now()
    with db() as connection:
        connection.execute('UPDATE jobs SET ' + ','.join(k + '=?' for k in values) + ' WHERE id=?', (*values.values(), job_id))


def cancelled(job_id):
    with db() as connection:
        return bool(connection.execute('SELECT cancel_requested FROM jobs WHERE id=?', (job_id,)).fetchone()[0])


def execute(job):
    global ACTIVE_PROCESS
    payload = json.loads(job['payload'])
    folder = DATA / 'jobs' / job['id']
    folder.mkdir(exist_ok=True)
    with db() as connection:
        row = connection.execute('SELECT * FROM analyses WHERE id=?', (job['analysis_id'],)).fetchone()
        record = json.loads(row['record'])
        events = [dict(r) for r in connection.execute('SELECT * FROM detections WHERE analysis_id=?', (row['id'],))]
        conversation = connection.execute('SELECT id,role,content,answer_source,generation FROM messages WHERE analysis_id=? ORDER BY id', (row['id'],)).fetchall()
        if payload.get('catalog_query') or penalty_question(payload.get('question','')):
            catalog=[dict(r) for r in connection.execute('SELECT * FROM rules')]
        else:
            from shoulder_context import measured_rule_question
            catalog=([dict(r) for r in connection.execute("SELECT * FROM rules WHERE id='SDP-05'")]
                     if measured_rule_question(payload.get('track_measurements'),payload.get('question','')) else [])
    spec = dict(source=row['source_path'], record=record, kind=job['kind'],
        directory=str(Path(row['source_path']).parent), progress=str(folder / 'progress.json'),
        result=str(folder / 'result.json'), detections=events, **payload)
    if job['kind'] == 'chat':
        history=model_history(conversation,spec.get('visual_window'))
        spec['history'] = [dict(role=r['role'],content=r['content']) for r in history]
        spec['history_message_ids']=[r['message_id'] for r in history]
        selected = next((event for event in events if event['id'] == payload.get('detection_id')), None)
        if selected and spec.get('visual_window') is None:
            window = reviewer_window(selected,record)
            if window is not None:
                spec['visual_window'] = window
            if spec.get('object_id') is None and selected['object_id'] is not None:
                spec['object_id'] = selected['object_id']
    if catalog:spec['catalog']=catalog
    config = folder / 'input.json'
    config.write_text(dump(spec))
    uses_gpu = job['kind'] in ['analysis', 'chat']
    lock = None
    process = None
    try:
        if cancelled(job['id']):
            raise ValueError('Operation cancelled.')
        if uses_gpu:
            require_model(model_key(record),allow_experimental_test=record.get('experimental_test',False))
            lock = (SDP / 'logs/.pipeline.lock').open('a')
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    update_job(job['id'], stage='Waiting for GPU 1')
                    if cancelled(job['id']):
                        raise ValueError('Operation cancelled.')
                    if STOP.is_set():
                        raise ValueError('The server is stopping.')
                    time.sleep(2)
            reading = gpu_status()
            if not reading['available']:
                raise ValueError('GPU 1 is unavailable. Check the model connection and retry.')
            if reading['power_limit_w'] > 200 or reading['temperature_c'] >= 75:
                raise ValueError('GPU 1 must be capped at 200 W and below 75°C. Retry once it is ready.')
            if not cooling_status()['ready']:
                raise ValueError('GPU 1 cooling helper is unavailable. Start SHAHEEN with cctvgpt/run.sh, then retry.')
        command = ['/usr/bin/nice', '-n', '19', PYTHON]
        if uses_gpu:
            command += [str(HERE / 'model_worker.py'), str(config)]
        elif job['kind']=='shoulder':
            command += [str(HERE.parent/'scripts/sdp/shaheen_shoulder_worker.py'),str(config)]
        else:
            command += [str(HERE / 'media_tools.py'), 'render', str(config)]
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU_UUID if uses_gpu else '',
            BNB_CUDA_VERSION='118', LD_LIBRARY_PATH='/usr/local/cuda-11.8/targets/x86_64-linux/lib',
            HF_HUB_OFFLINE='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
        with PROCESS_LOCK, (folder / 'worker.log').open('w') as log:
            if STOP.is_set():
                raise ValueError('The server is stopping. Retry after restarting it.')
            process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
            ACTIVE_PROCESS = process
        started = last_progress = time.monotonic()
        gpu_started=None
        previous = ''
        while process.poll() is None:
            if cancelled(job['id']):
                raise ValueError('Operation cancelled. The saved video is available for retry.')
            if STOP.is_set():
                raise ValueError('The server is stopping. Retry after restarting it.')
            path = folder / 'progress.json'
            if path.exists():
                content = path.read_text()
                if content != previous:
                    previous = content
                    last_progress = time.monotonic()
                    progress = json.loads(content)
                    update_job(job['id'], stage=progress['stage'], result=dump(progress))
            if time.monotonic() - last_progress > 600:
                raise ValueError('The operation made no progress for ten minutes. Retry or use a shorter video.')
            if uses_gpu:
                reading = gpu_status()
                if not reading['available'] or reading['power_limit_w'] > 200 or reading['temperature_c'] >= 75:
                    raise ValueError('The GPU readiness or temperature check stopped this operation.')
                cooling=cooling_status()
                # Long source decoding can precede CUDA initialization. Begin
                # the fan-target grace period when the model uses GPU memory.
                if reading.get('memory_mb',0)>100:
                    if gpu_started is None:gpu_started=time.monotonic()
                else:gpu_started=None
                if not cooling['ready'] or (gpu_started is not None and time.monotonic()-gpu_started>10 and not cooling['full']):
                    raise ValueError('GPU 1 fan control stopped this operation. Restart SHAHEEN with cctvgpt/run.sh and retry.')
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                pass
        path = folder / 'result.json'
        result = json.loads(path.read_text()) if path.exists() else {}
        if process.returncode or result.get('error'):
            raise ValueError(result.get('error') or 'The model worker stopped. Retry or choose another video.')
        if uses_gpu:validate_model_result(result,record)
        if job['kind']=='shoulder' and (result.get('state') not in {'pass_candidate','passing_completion','shoulder_occupancy','no_pass_observed','insufficient_evidence'} or not result.get('images')):
            raise ValueError('The shoulder worker returned incomplete evidence.')
        with db() as connection:
            if job['kind'] == 'analysis':
                record.update(result['record'])
                connection.execute("UPDATE analyses SET status='completed',completed_at=?,summary=?,record=?,error=NULL,revision=revision+1 WHERE id=?",
                    (now(), result['answer'], dump(record), row['id']))
                connection.execute('INSERT INTO messages(analysis_id,role,content,created_at,answer_source,generation) VALUES(?,?,?,?,?,?)',
                    (row['id'], 'assistant', result['answer'], now(),result.get('answer_source','sama_model'),dump(result.get('generation',{}))))
                if record.get('shoulder_camera_calibration') and not connection.execute(
                        "SELECT 1 FROM jobs WHERE analysis_id=? AND kind='shoulder' AND status IN ('queued','running','completed')",(row['id'],)).fetchone():
                    enqueue(connection,job['user_id'],row['id'],'shoulder',dict(calibration=record['shoulder_camera_calibration']))
                notify(connection, job['user_id'], 'analysis_completed', 'Analysis completed: ' + row['filename'], row['id'])
            elif job['kind'] == 'chat':
                connection.execute('INSERT INTO messages(analysis_id,role,content,detection_id,created_at,answer_source,generation) VALUES(?,?,?,?,?,?,?)',
                    (row['id'], 'assistant', result['answer'], payload.get('detection_id'), now(),result.get('answer_source','sama_model'),dump(result.get('generation',{}))))
            connection.execute("UPDATE jobs SET status='completed',stage='Completed',result=?,updated_at=? WHERE id=?",
                (dump(result), now(), job['id']))
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if lock:
            lock.close()
        with PROCESS_LOCK:
            if ACTIVE_PROCESS is process:
                ACTIVE_PROCESS = None


def queue_loop():
    last_sync = 0
    while not STOP.is_set():
        job = None
        try:
            with db() as connection:
                if time.monotonic() - last_sync > 30:
                    import_saved_results(connection)
                    last_sync = time.monotonic()
                job = connection.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created_at LIMIT 1").fetchone()
                if job:
                    connection.execute("UPDATE jobs SET status='running',stage='Starting',updated_at=? WHERE id=?", (now(), job['id']))
            if not job:
                time.sleep(1)
                continue
            execute(job)
        except Exception as exc:
            if job:
                update_job(job['id'], status='failed', stage='Failed', error=str(exc))
                with db() as connection:
                    if job['kind'] == 'analysis':
                        connection.execute("UPDATE analyses SET status='failed',error=? WHERE id=?", (str(exc), job['analysis_id']))
                        partial_path = DATA / 'jobs' / job['id'] / 'result.json'
                        if partial_path.exists():
                            partial = json.loads(partial_path.read_text())
                            if partial.get('answer'):
                                connection.execute('UPDATE analyses SET summary=?,record=? WHERE id=?',
                                    (partial['answer'], dump(partial['record']), job['analysis_id']))
                                connection.execute('INSERT INTO messages(analysis_id,role,content,created_at,answer_source,generation) VALUES(?,?,?,?,?,?)',
                                    (job['analysis_id'], 'assistant', partial['answer'], now(),partial.get('answer_source','sama_model'),dump(partial.get('generation',{}))))
                        notify(connection, job['user_id'], 'analysis_failed', 'Analysis failed. Open it to retry.', job['analysis_id'])
                    elif job['kind'] == 'chat':
                        connection.execute('INSERT INTO messages(analysis_id,role,content,created_at,answer_source) VALUES(?,?,?,?,?)',
                            (job['analysis_id'], 'assistant', 'This question could not be completed: ' + str(exc), now(),'error'))
            time.sleep(1)


def start_queue():
    threading.Thread(target=queue_loop, name='cctvgpt-single-worker', daemon=True).start()


def stop_queue():
    STOP.set()
    with PROCESS_LOCK:
        process = ACTIVE_PROCESS
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
