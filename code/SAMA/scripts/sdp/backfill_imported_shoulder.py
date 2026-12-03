"""Attach current CPU shoulder evidence to imported analyses with verified cached vehicle masks."""
import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import uuid

import cv2

from shaheen_shoulder_worker import write_evidence
from shoulder_regions import region_list
from shoulder_vehicle_tracks import digest, COUNT_METADATA_EXTRACTOR
from test_sama_videos import save_json

HERE=Path(__file__).resolve().parent
SDP=HERE.parents[2]
STUDIES=SDP/'SDP-sama'
LAYOUT=STUDIES/'shoulder_pass_multiregion_v2'
BASE=STUDIES/'shoulder_pass_geometry_v1'
CURRENT=STUDIES/'shoulder_pass_motion_v3'
METHOD='shoulder_motion_v3'


def read(path):
    return json.loads(path.read_text())


def signature(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def load_inputs():
    """Source coordinates, cache hashes and code integrity only; no scores, categories or intervals."""
    pinned=read(CURRENT/'design.json')
    if pinned['calibrations']!=digest(LAYOUT/'design.json'):
        raise ValueError('Published camera layout changed')
    layout=read(LAYOUT/'design.json')
    rules=dict(pinned['rules'],**{'shoulder_pass_geometry.py':layout['geometry'],'shoulder_regions.py':layout['regions_rule']})
    for name,expected in rules.items():
        if digest(HERE/name)!=expected:raise ValueError('Motion rule changed: '+name)
    presets=read(LAYOUT/'calibrations.json')
    by_sha={}
    for key,item in layout['cases'].items():
        if not item['regions']:continue
        source=Path(item['video']).resolve(); sha=item['sha'];preset=presets[str(source)]
        if sha!=preset['sha'] or region_list(preset['calibration'])!=region_list(item):
            raise ValueError('Published calibration differs from pinned camera setup')
        cached=next((p for root in (LAYOUT,BASE) if (p:=root/'detections'/(key+'.json')).is_file()),None)
        if cached is None or digest(cached)!=item['tracks_sha']:
            raise ValueError('Missing or changed detection cache for '+key)
        if sha in by_sha:raise ValueError('Duplicate calibrations for the same footage')
        by_sha[sha]=dict(source=source,cache=cached,tracks_sha=item['tracks_sha'],calibration=preset['calibration'],size=source.stat().st_size)
    return by_sha,signature(rules)


def job_state(db,aid,user,default,version,sha,cache_sha):
    jobs=db.execute("""SELECT id,payload,result,status FROM jobs WHERE analysis_id=? AND user_id=? AND kind='shoulder'
                        ORDER BY created_at DESC,rowid DESC""",(aid,user)).fetchall()
    if any(j['status'] in ('queued','running') for j in jobs):
        return 'active',None,None
    # A user's selected camera boundaries take precedence, including a prior single-region setup.
    cal=json.loads(jobs[0]['payload']).get('calibration') if jobs else default
    if not cal: return 'invalid_previous_calibration',None,None
    try: region_list(cal)
    except (ValueError,TypeError):return 'invalid_previous_calibration',None,None
    parent=jobs[0]['id'] if jobs else None
    if jobs and jobs[0]['status']=='completed':
        result=json.loads(jobs[0]['result'] or '{}')
        expected=dict(rules_sha=version,source_sha=sha,cache_sha=cache_sha,calibration_sha=signature(cal))
        if result.get('method')==METHOD and result.get('imported_evidence')==expected:
            return 'already_current',cal,parent
    return 'ready',cal,parent


def materialize(data):
    # OpenCV video decoding may create its own FFmpeg threads even with cv2.setNumThreads(1).
    if hasattr(os,'sched_setaffinity'):
        os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    cv2.setNumThreads(1)
    inputs,version=load_inputs();sizes={v['size'] for v in inputs.values()}
    jobs=data/'jobs';jobs.mkdir(exist_ok=True,mode=0o700)
    counts=Counter();per_source={};new_jobs=[];processed_sources=set()
    with closing(sqlite3.connect((data/'cctvgpt.sqlite3').resolve().as_uri()+'?mode=rw',uri=True,timeout=4)) as db:
        db.row_factory=sqlite3.Row;db.execute('PRAGMA foreign_keys=ON')
        analyses=db.execute("SELECT id,user_id,source_path FROM analyses WHERE origin='imported' AND status='completed' ORDER BY source_path,user_id,id").fetchall()
        counts['imported_completed']=len(analyses)
        by_file={}
        for a in analyses:
            by_file.setdefault(Path(a['source_path']).resolve(),[]).append(a)
        counts['imported_distinct_paths']=len(by_file)
        counts['calibrated_sources_available']=len(inputs)
        for path,views in by_file.items():
            if not path.is_file() or path.stat().st_size not in sizes:continue
            sha=digest(path)
            if sha not in inputs:continue
            item=inputs[sha];processed_sources.add(sha)
            source_counts=per_source.setdefault(sha,dict(filename=path.name,views=0,states={},statuses={}))
            source_counts['views']+=len(views);counts['matching_views']+=len(views)
            raw=read(item['cache'])
            if raw['source_sha']!=sha or raw['extractor_sha'] not in (digest(HERE/'shoulder_vehicle_tracks.py'),COUNT_METADATA_EXTRACTOR):
                raise ValueError('Cached tracks do not match detector or source')
            with tempfile.TemporaryDirectory(prefix='.import-evidence-',dir=jobs) as staging:
                staging=Path(staging);calculated={}
                for a in views:
                    aid,user=a['id'],a['user_id']
                    status,cal,previous=job_state(db,aid,user,item['calibration'],version,sha,item['tracks_sha'])
                    if status=='ready':
                        key=signature(cal)
                        if key not in calculated:
                            folder=staging/key;folder.mkdir(mode=0o700)
                            res=write_evidence(str(path),cal,raw,folder)
                            if res['method']!=METHOD or not res['images']:raise ValueError('Incomplete current evidence')
                            calculated[key]=res
                        result=dict(calculated[key],imported_evidence=dict(rules_sha=version,source_sha=sha,cache_sha=item['tracks_sha'],calibration_sha=key))
                        job='JOB-'+uuid.uuid4().hex[:12].upper()
                        pending=staging/job
                        shutil.copytree(staging/key,pending,copy_function=os.link,ignore=shutil.ignore_patterns('result.json'))
                        payload=dict(calibration=cal,imported_evidence=dict(previous_job=previous,cache_sha=item['tracks_sha'],source_sha=sha))
                        save_json(pending/'input.json',dict(source=str(path),kind='shoulder',result=str(jobs/job/'result.json'),**payload))
                        save_json(pending/'result.json',result)
                        stamp=datetime.now(timezone.utc).isoformat()
                        destination=jobs/job
                        installed=False
                        try:
                            db.execute('BEGIN IMMEDIATE')
                            current=db.execute('SELECT source_path,origin,status FROM analyses WHERE id=? AND user_id=?',(aid,user)).fetchone()
                            again,camera,latest=job_state(db,aid,user,item['calibration'],version,sha,item['tracks_sha'])
                            if not current or current['status']!='completed' or current['origin']!='imported' or Path(current['source_path']).resolve()!=path:
                                status='analysis_changed'
                            elif again!='ready' or signature(camera)!=key or latest!=previous:
                                status=again if again!='ready' else 'calibration_changed'
                            else:
                                pending.rename(destination);installed=True
                                db.execute("""INSERT INTO jobs(id,user_id,analysis_id,kind,status,stage,payload,result,created_at,updated_at)
                                             VALUES (?,?,?,'shoulder','completed','Completed',?,?,?,?)""",
                                           (job,user,aid,json.dumps(payload),json.dumps(result),stamp,stamp))
                                status='created'
                            db.commit()
                        except Exception:
                            db.rollback()
                            if installed and not db.execute('SELECT 1 FROM jobs WHERE id=?',(job,)).fetchone():
                                shutil.rmtree(destination)
                            raise
                        if status=='created':
                            new_jobs.append(dict(analysis=aid,job=job,state=result['state'],custom=region_list(cal)!=region_list(item['calibration'])))
                            states=source_counts['states'];states[result['state']]=states.get(result['state'],0)+1
                    counts[status]+=1
                    statuses=source_counts['statuses'];statuses[status]=statuses.get(status,0)+1
            print(path.name,source_counts['statuses'],flush=True)
    counts['matching_sources']=len(processed_sources)
    return dict(completed=True,method=METHOD,rules_sha=version,ran_at=datetime.now(timezone.utc).isoformat(),counts=dict(counts),
                sources=per_source,created_jobs=new_jobs)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path(os.environ.get('CCTVGPT_DATA_DIR',SDP/'SAMA/cctvgpt/var')))
    parser.add_argument('--record',type=Path,help='Override the report path for this run.')
    args=parser.parse_args()
    summary=materialize(args.data.resolve())
    report=args.record or CURRENT/'imported_evidence_backfill.json'
    if args.record is None and report.exists():
        # Keep the original list of installed job IDs available for future audits.
        suffix=summary['ran_at'].replace(':','-') if summary['created_jobs'] else 'recheck'
        report=CURRENT/f'imported_evidence_{suffix}.json'
    save_json(report,summary)
    print(json.dumps(summary['counts']))
