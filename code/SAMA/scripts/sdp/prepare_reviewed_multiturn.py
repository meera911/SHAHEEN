#!/usr/bin/env python3
"""Prepare source-separated SAMA-8B conversations from actual saved visual reviews."""
import argparse
import hashlib
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

SDP=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(SDP/'SAMA/cctvgpt'))
from training_review import annotation_sources,export_reviews

OUT=SDP/'SDP-sama/reviewed_multiturn_8b'


def source_index():
    sources={}
    for split,row in annotation_sources():
        key=row['source_video_sha256']
        if key in sources:raise ValueError('A reviewed-training source occurs twice or across splits: '+row['video_id'])
        sources[key]=dict(split=split,video=row['video'],video_id=row['video_id'],
            frame_count=row['frame_count'],fps=row['fps'])
    return sources


def file_hash(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def prepare(reviews,sources,categories):
    """Reference answers are never inputs; only reviewed observations become targets."""
    grouped=defaultdict(list)
    for row in reviews:
        key=row['source_video_sha256'];source=sources.get(key)
        if not source or row['split'] not in ['train','validation'] or row['split']!=source['split']:
            raise ValueError('Review is outside the fixed training/validation sources.')
        if Path(row['video']).resolve()!=Path(source['video']).resolve():raise ValueError('Review source path changed.')
        if row.get('annotation_source')!='reviewer':raise ValueError('Only saved reviewer annotations are accepted.')
        grouped[key].append(dict(row))
    examples={'train':[],'validation':[]};excluded=[]
    menu='\n'.join(key+': '+name for key,name in sorted(categories.items()))
    for key,rows in grouped.items():
        source=sources[key]
        if file_hash(source['video'])!=key:raise ValueError('Reviewed source bytes changed: '+source['video_id'])
        reasons=set();kinds={row['kind'] for row in rows}
        if kinds-{'event','normal_clip'} or len(kinds)!=1:raise ValueError('A source must contain events or one normal assessment.')
        normal=kinds=={'normal_clip'}
        if normal and len(rows)!=1:raise ValueError('Multiple normal assessments for one source.')
        for row in rows:
            if row['class_id'] not in categories:raise ValueError('Unknown reviewed category.')
            if normal:
                if row['class_id'] not in {'SDP-18','SDP-19','SDP-20'}:raise ValueError('Normal assessment uses an event category.')
                continue
            if row['class_id'] in {'SDP-18','SDP-19','SDP-20'}:raise ValueError('An event uses a normal category.')
            frames=[row.get(field) for field in ['start_frame','end_frame','key_frame']]
            if (any(type(frame) is not int for frame in frames) or
                    not 0<=frames[0]<=frames[2]<=frames[1]<source['frame_count']):
                raise ValueError('Review needs valid source start/end/key frames.')
            if row.get('track_id') is None or not row.get('explanation','').strip():
                raise ValueError('Review needs a vehicle track and observed explanation.')
            basis=row.get('evidence_basis') or 'unknown'
            if basis=='source_report':reasons.add('external_context_required')
            elif basis!='visible':reasons.add('visual_evidence_not_confirmed')
        if reasons:
            excluded.append(dict(video_id=source['video_id'],source_video_sha256=key,split=source['split'],
                reasons=sorted(reasons),reviews=rows))
            continue
        ids=sorted({row['class_id'] for row in rows})
        if normal:
            observation='The reviewer assessed this clip as normal driving: '+categories[ids[0]]+'.'
            timing='No violation event interval or key frame was marked for this normal-driving assessment.'
            explanation=observation
        else:
            rows=sorted(rows,key=lambda row:(row['start_frame'],row['class_id']))
            observation='\n'.join(row['explanation'].strip() for row in rows)
            timing='\n'.join(f'{row["class_id"]}: source frames {row["start_frame"]}–{row["end_frame"]} inclusive; '
                f'key frame {row["key_frame"]} ({row["key_frame"]/source["fps"]:.3f} s).'
                for row in rows)
            explanation='\n'.join(categories[row['class_id']]+': '+row['explanation'].strip() for row in rows)
        messages=[]
        turns=[(f'<video>\nThis source has {source["frame_count"]} frames at {source["fps"]:g} FPS. Describe the visible events.',observation),
            ('Which category IDs apply?\n'+menu,'\n'.join(category+': '+categories[category] for category in ids)),
            ('Which source frame intervals and key frames support these events? Use zero-based indices and inclusive end frames.',timing),
            ('Explain the visible evidence for those categories.',explanation)]
        for question,answer in turns:messages.extend([dict(role='user',content=question),dict(role='assistant',content=answer)])
        examples[source['split']].append(dict(id='reviewed_'+key[:16],video_id=source['video_id'],
            video=source['video'],source_video_sha256=key,source_hash_verified_at_preparation=True,
            split=source['split'],frame_count=source['frame_count'],fps=source['fps'],messages=messages,
            class_ids=ids,annotation_source='saved_reviewer',evidence_basis='visible',
            temporal_targets=[] if normal else [dict(class_id=row['class_id'],start_frame=row['start_frame'],
                end_frame=row['end_frame'],key_frame=row['key_frame'],track_id=row['track_id']) for row in rows]))
    return examples,excluded


def write_json(path,value):
    temporary=path.with_suffix(path.suffix+'.partial');temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');temporary.replace(path)


def write_jsonl(path,rows):
    temporary=path.with_suffix('.partial');temporary.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows));temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database',type=Path,default=SDP/'SAMA/cctvgpt/var/cctvgpt.sqlite3')
    parser.add_argument('--user-id',type=int,default=1)
    parser.add_argument('--input',type=Path,help='Optional exported reviewed JSONL instead of reading the database')
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    with sqlite3.connect('file:'+str(args.database.resolve())+'?mode=ro',uri=True) as connection:
        connection.row_factory=sqlite3.Row
        categories={row['id']:row['name_en'] for row in connection.execute('SELECT id,name_en FROM rules')}
        reviews=([json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
            if args.input else export_reviews(connection,args.user_id))
    examples,excluded=prepare(reviews,source_index(),categories)
    args.output.mkdir(parents=True,exist_ok=True)
    for split,rows in examples.items():write_jsonl(args.output/(split+'.jsonl'),rows)
    write_jsonl(args.output/'context_required.jsonl',excluded)
    train=len(examples['train']);validation=len(examples['validation'])
    summary=dict(schema='reviewed-visual-multiturn-v1',base_model='SAMA-8B',
        train_sources=train,validation_sources=validation,reviewed_rows_read=len(reviews),
        excluded_sources=len(excluded),dataset_prepared=bool(train and validation),
        state='prepared_requires_training_and_evaluation' if train and validation else 'waiting_for_reviewed_visual_examples',
        reference_answers_used=False,test_sources_used=False,source_hashes_verified=True,
        external_cause_labels_used_as_visual_targets=False,fees_in_visual_training_targets=False,
        requires_new_visual_feature_cache=True,training_started=False,automatic_event_timing_trained=False,
        output=str(args.output),next_step='Complete visible-evidence reviews in SHAHEEN, then rerun this command. '
            'A prepared dataset still needs new feature extraction, training and evaluation; it does not approve a model.')
    write_json(args.output/'data_summary.json',summary);print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
