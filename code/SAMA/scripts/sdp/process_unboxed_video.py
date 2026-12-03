#!/usr/bin/env python3
"""Run the supplied unboxed clip through SHAHEEN with guarded native SAMA-8B masks."""
import hashlib
import http.cookiejar
import json
import time
import urllib.request
import urllib.error
import uuid
from pathlib import Path

from resume_work import SDP,gpu_readings
from run_8b_finetuning import fans_ready

BASE='http://127.0.0.1:8787'
SOURCE=SDP/'SDP/SDP/SDP-Dataset/15. 4.mp4'
RESULT=SDP/'reports/shaheen/unboxed_video_result.json'
STATUS=SDP/'logs/unboxed_video_status.json'


def save(path,value):
    temporary=path.with_suffix('.partial');temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def main():
    opener=urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    csrf=''
    def request(path,value=None,content_type='application/json'):
        data=json.dumps(value).encode() if value is not None and content_type=='application/json' else value
        headers={'Content-Type':content_type,'X-CSRF-Token':csrf} if value is not None else {}
        with opener.open(urllib.request.Request(BASE+path,data=data,headers=headers),timeout=100) as response:
            return json.load(response)
    deadline=time.monotonic()+60
    while True:
        try:
            csrf=request('/api/session')['csrf'];break
        except urllib.error.URLError:
            if time.monotonic()>deadline:raise
            time.sleep(1)
    csrf=request('/api/login',dict(email='demo',password='DemoCCTV2026!'))['csrf']
    digest=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    previous={}
    if STATUS.exists():previous=json.loads(STATUS.read_text())
    analysis_id=previous.get('analysis_id') if previous.get('source_sha256')==digest else None
    job_id=previous.get('job_id') if analysis_id else None
    deadline=time.monotonic()+60
    while not fans_ready():
        if time.monotonic()>deadline:raise ValueError('GPU-1 fan targets did not reach 100%.')
        time.sleep(2)
    gpu_readings(200)
    if not analysis_id:
        boundary='shaheen-'+uuid.uuid4().hex
        values=dict(model='sama-8b',instruction='Describe the visible movements of the vehicles. Do not infer hidden causes.',
            target='the gray SUV on the left road shoulder')
        pieces=[]
        for key,value in values.items():
            pieces.append((f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n').encode())
        pieces.append((f'--{boundary}\r\nContent-Disposition: form-data; name="video"; filename="15.4-unboxed-native-SAMA-8B.mp4"\r\nContent-Type: video/mp4\r\n\r\n').encode()+SOURCE.read_bytes()+b'\r\n')
        pieces.append(f'--{boundary}--\r\n'.encode())
        created=request('/api/upload',b''.join(pieces),'multipart/form-data; boundary='+boundary)
        analysis_id=created['analysis_id'];job_id=created['job_id']
        save(STATUS,dict(state='running',analysis_id=analysis_id,job_id=job_id,source_sha256=digest,source=str(SOURCE)))
    started=time.monotonic()
    try:
        while True:
            analysis=request('/api/analyses/'+analysis_id)
            if analysis['status']=='completed':break
            if analysis['status']=='failed':raise ValueError(analysis.get('error') or 'Native-mask analysis failed.')
            if time.monotonic()-started>1200:raise ValueError('Unboxed analysis exceeded its 20-minute budget.')
            if not fans_ready():raise ValueError('GPU-1 fan guard is no longer ready.')
            gpu_readings(200)
            save(STATUS,dict(state='running',analysis_id=analysis_id,job_id=job_id,source_sha256=digest,
                source=str(SOURCE),stage=next((job['stage'] for job in analysis['jobs'] if job['id']==job_id),'Working')))
            time.sleep(5)
    except BaseException:
        if job_id:request('/api/jobs/'+job_id+'/cancel',{})
        raise
    # Read the real saved record; do not treat nonempty masks as accuracy evidence.
    import sqlite3
    from PIL import Image
    with sqlite3.connect('file:'+str(SDP/'SAMA/cctvgpt/var/cctvgpt.sqlite3')+'?mode=ro',uri=True) as connection:
        record=json.loads(connection.execute('SELECT record FROM analyses WHERE id=?',(analysis_id,)).fetchone()[0])
    masks=sorted((Path(record['mask_root'])/'track_0').glob('frame_*.png'))
    nonempty=0
    for mask in masks:
        with Image.open(mask) as image:nonempty+=image.getbbox() is not None
    result=dict(passed=len(masks)==analysis['frame_count'],video_id='15.4',analysis_id=analysis_id,
        source=str(SOURCE),source_sha256=digest,url=BASE+'/#/analysis/'+analysis_id,model='SAMA-8B',
        input_boxes_used=False,input_masks_used=False,language_target=record['target'],
        source_frames=analysis['frame_count'],mask_frames=len(masks),nonempty_masks=nonempty,
        mask_root=record['mask_root'],overlay_path=record.get('overlay_path'),description=analysis['summary'],
        quality_approved=False,independent_accuracy_test=False,training_data_modified=False,
        seconds_observed=round(time.monotonic()-started,1))
    save(RESULT,result);save(STATUS,dict(state='complete',analysis_id=analysis_id,job_id=job_id,source_sha256=digest,result=str(RESULT)))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
