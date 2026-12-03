"""Source-deduplicated review queue; reference labels never become model findings."""
import json
import re
from collections import defaultdict
from pathlib import Path
from functools import lru_cache
from review_support import evidence_issue
from dialogue_review import QUESTIONS, saved_review

SDP=Path(__file__).resolve().parents[2]
SPLITS=SDP/'SDP-sama/multiturn_8b_v2'


def video_key(value):
    return re.sub(r'\s+','',str(value))


@lru_cache(maxsize=4)
def _sources(signatures):
    return tuple((split,json.loads(line)) for split,path,_,_ in signatures
        for line in Path(path).read_text().splitlines() if line.strip())


def annotation_sources():
    signatures=[]
    # Test and development sources stay outside the annotation workflow.
    for split in ['train','validation']:
        path=SPLITS/(split+'.jsonl')
        if path.exists():
            stat=path.stat();signatures.append((split,str(path.resolve()),stat.st_mtime_ns,stat.st_size))
    return _sources(tuple(signatures))


@lru_cache(maxsize=2)
def _assistant_observations(path,modified,size):
    value=json.loads(Path(path).read_text())
    return {video_key(row['video_id']):row for row in value.get('records',[])}


def assistant_observation(annotation,split):
    if split!='train':return None
    path=SDP/'SDP-sama/multiturn_8b_v4/visual_review/observations.json'
    try:
        stat=path.stat();row=_assistant_observations(str(path),stat.st_mtime_ns,stat.st_size).get(video_key(annotation['video_id']))
    except (OSError,ValueError,KeyError,TypeError):return None
    if not row or row.get('source_sha256')!=annotation['source_video_sha256'] or row.get('human_verified') is not False:
        return None
    return dict(scene=row['scene'],actor=row['actor'],sample_frames=row['sample_frames'],human_verified=False,
        origin='assistant_sampled_frame_inspection',exact_event_boundaries_available=False,
        category_needs_review=not row['category_training_eligible'],review_reason=row.get('category_exclusion_reason',''))


def source_review_context(analysis):
    record=json.loads(analysis['record'])
    for split,row in annotation_sources():
        if (video_key(row['video_id'])!=video_key(record.get('video_id','')) or
            Path(row['video']).resolve()!=Path(analysis['source_path']).resolve()):continue
        answers=[message['content'] for message in row['messages'] if message['role']=='assistant']
        identifiers=sorted(set(re.findall(r'\bplate(?:\s+number)?\s*[(:#-]?\s*(\d+)',' '.join(answers),re.I)))
        flags=[]
        if row['class_id'] in {'SDP-02','SDP-08'}:flags.append('cause_or_condition')
        if identifiers:flags.append('identifier_role')
        return dict(video_id=row['video_id'],split=split,reference_class_id=row['class_id'],
            reference_scene=answers[0] if answers else '',reference_labels_verified=False,
            reference_is_model_prediction=False,source_video_sha256=row['source_video_sha256'],
            flags=flags,identifiers=identifiers,evidence_basis='unknown',assistant_observation=assistant_observation(row,split))
    return None


def complete_event(event,record):
    fields=['start_frame','end_frame','key_frame','object_id']
    if any(event[key] is None for key in fields) or evidence_issue(event):return False
    return (event['class_id'] in {f'SDP-{i:02d}' for i in range(1,18)} and
        0<=event['start_frame']<=event['key_frame']<=event['end_frame']<record['frame_count'] and
        event['object_id'] in record.get('tracks',[]))


def queue_items(connection,user_id):
    annotations=annotation_sources()
    analyses=defaultdict(list)
    for row in connection.execute("SELECT * FROM analyses WHERE user_id=? AND origin='imported' AND status='completed'",(user_id,)):
        record=json.loads(row['record'])
        analyses[video_key(record.get('video_id',''))].append((dict(row),record))
    detections=defaultdict(list)
    for row in connection.execute("SELECT d.* FROM detections d JOIN analyses a ON a.id=d.analysis_id WHERE a.user_id=? AND d.source='reviewer'",(user_id,)):
        detections[row['analysis_id']].append(dict(row))
    rules={row['id']:dict(row) for row in connection.execute('SELECT id,name_en,name_ar FROM rules')}
    result=[];seen=set()
    for split,annotation in annotations:
        if annotation['source_video_sha256'] in seen:continue
        seen.add(annotation['source_video_sha256'])
        options=[]
        for analysis,record in analyses[video_key(annotation['video_id'])]:
            if Path(analysis['source_path']).resolve()!=Path(annotation['video']).resolve():continue
            events=detections[analysis['id']]
            complete=bool(events) and all(complete_event(event,record) for event in events)
            normal=analysis['finding']=='none' and analysis['reviewed_class_id'] in ['SDP-18','SDP-19','SDP-20']
            state='complete' if normal or complete else 'partial' if events or analysis['finding']=='none' else 'pending'
            # Prefer an already reviewed version, otherwise the 8B result.
            dialogue=saved_review(connection,analysis,annotation)
            visible=normal or (complete and all(event.get('evidence_basis')=='visible' for event in events))
            dialogue_state=('ready' if state=='complete' and visible else 'needs_event_review') if dialogue['state']=='saved' else dialogue['state']
            priority=(state=='complete',state=='partial',dialogue_state=='ready',dialogue['state']=='saved',record.get('model_key')=='sama-8b')
            options.append((priority,analysis,record,state,events,dialogue_state))
        if not options:continue
        _,analysis,record,state,events,dialogue_state=max(options,key=lambda item:item[0])
        normal=analysis['finding']=='none' and analysis['reviewed_class_id'] is not None
        reference=rules.get(annotation['class_id'],{})
        context=source_review_context(analysis) or {}
        result.append(dict(video_id=annotation['video_id'],split=split,analysis_id=analysis['id'],
            reference_category_id=annotation['class_id'],reference_category=reference.get('name_en',annotation['class_id']),
            reference_category_ar=reference.get('name_ar'),reference_is_verified=False,
            evidence_flags=context.get('flags',[]),evidence_issues=[issue for event in events if (issue:=evidence_issue(event))],
            finding=analysis['finding'],review_state=state,dialogue_state=dialogue_state,tracks=len(record.get('tracks',[])),
            duration=record['duration'],frame_count=record['frame_count'],
            reviewed_category_ids=[analysis['reviewed_class_id']] if normal else sorted({event['class_id'] for event in events})))
    return sorted(result,key=lambda row:(int(row['reference_category_id'][-2:])<18,row['review_state']=='complete',tuple(int(piece) for piece in video_key(row['video_id']).split('.'))))


def export_reviews(connection,user_id):
    """Export complete source-level reviews, retaining their train/validation boundary."""
    source={}
    for split in ['train','validation']:
        path=SPLITS/(split+'.jsonl')
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    row=json.loads(line);source[video_key(row['video_id'])]=row
    results=[];seen=set()
    for item in queue_items(connection,user_id):
        if item['review_state']!='complete':continue
        row=connection.execute('SELECT * FROM analyses WHERE id=? AND user_id=?',(item['analysis_id'],user_id)).fetchone()
        annotation=source[video_key(item['video_id'])]
        common=dict(video_id=item['video_id'],video=row['source_path'],analysis_id=row['id'],split=item['split'],
            source_video_sha256=annotation['source_video_sha256'],source_hash_verified_at_export=False,
            reference_class_id=item['reference_category_id'],annotation_source='reviewer',reviewed_by_user_id=user_id,
            reviewed_at=row['reviewed_at'],frame_index_base=0,end_frame_inclusive=True)
        if row['finding']=='none':
            results.append(dict(common,kind='normal_clip',class_id=row['reviewed_class_id'],
                start_frame=None,end_frame=None,key_frame=None,track_id=None))
        else:
            for event in connection.execute("SELECT * FROM detections WHERE analysis_id=? AND source='reviewer' ORDER BY created_at,id",(row['id'],)):
                event=dict(event)
                key=(common['source_video_sha256'],event['class_id'],event['start_frame'],event['end_frame'],event['key_frame'],event['object_id'])
                if key in seen:continue
                seen.add(key)
                results.append(dict(common,kind='event',class_id=event['class_id'],start_frame=event['start_frame'],
                    end_frame=event['end_frame'],key_frame=event['key_frame'],track_id=event['object_id'],
                    explanation=event['explanation'],reviewed_at=event['created_at'],
                    evidence_basis=event.get('evidence_basis') or 'unknown',source_reference=event.get('source_reference') or '',
                    visual_only_training_eligible=event.get('evidence_basis')=='visible'))
    return results


def export_dialogues(connection,user_id):
    """Only current saved answers with complete, visual source reviews qualify."""
    reviews=defaultdict(list)
    for row in export_reviews(connection,user_id):reviews[row['analysis_id']].append(row)
    result=[]
    for item in queue_items(connection,user_id):
        if item['dialogue_state']!='ready':continue
        analysis=connection.execute('SELECT * FROM analyses WHERE id=? AND user_id=?',
            (item['analysis_id'],user_id)).fetchone()
        context=source_review_context(analysis)
        saved=saved_review(connection,analysis,context)
        source_reviews=reviews.get(analysis['id'],[])
        if not source_reviews or saved['state']!='saved':continue
        messages=[message for key,question in QUESTIONS for message in
            [dict(role='user',content=question),dict(role='assistant',content=saved['answers'][key])]]
        result.append(dict(video_id=item['video_id'],video=analysis['source_path'],split=item['split'],
            analysis_id=analysis['id'],source_video_sha256=context['source_video_sha256'],
            annotation_source='saved_reviewer_dialogue',dialogue_schema=saved['schema'],
            reviewed_by_user_id=saved['reviewed_by_user_id'],reviewed_at=saved['reviewed_at'],
            review_sha256=saved['review_sha256'],finding=analysis['finding'],
            reviewed_class_id=analysis['reviewed_class_id'],messages=messages,reviews=source_reviews,
            class_ids=sorted({row['class_id'] for row in source_reviews}),
            visual_only_training_eligible=True,source_hash_verified_at_export=False))
    return result
