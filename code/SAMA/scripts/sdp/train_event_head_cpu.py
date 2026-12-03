#!/usr/bin/env python3
"""CPU-only event-presence and interval heads on frozen SAMA frame features.

This is a separate diagnostic model, not an 8B language or mask fine-tune.
Only the original train split fits preprocessing, heads and interval priors.
"""
import hashlib
import html
import json
import math
import os
from pathlib import Path
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'

from prepare_8b_v6 import SOURCE,OLD_FEATURES,digest,read,rows,sample_indices
from prepare_timestamp_groundtruth import resolved_timelines,video_id
from finetune_8b_v6 import interval_iou
from finetune_sama_8b import RECIPE
from resume_work import SDP
from test_sama_videos import save_json

OUT=SDP/'SDP-sama/event_head_cpu_v1'
STORAGE=Path('/media/basit/Backup Plus/SDP-training/SAMA_8B_EVENT_HEAD_CPU_V1')
DIMENSIONS=64
SEED=20261201
RIDGE=1.


def progress(stage,**values):
    save_json(OUT/'worker_progress.json',dict(stage=stage,updated_at=time.time(),cuda_used=False,**values))


def timeline_edges(times,duration):
    if (not times or not math.isfinite(duration) or any(not math.isfinite(t) for t in times) or
        duration<=0 or times[0]<0 or times[-1]>=duration):
        raise ValueError('Sample times must lie inside the source clip.')
    if any(b<=a for a,b in zip(times,times[1:])):raise ValueError('Sample times must increase.')
    return [0.]+[(a+b)/2 for a,b in zip(times,times[1:])]+[duration]


def occupancy(edges,interval):
    if interval is None:return [0.]*(len(edges)-1)
    start,end=interval
    if not 0<=start<end<=edges[-1]+1e-8:raise ValueError('Ground truth lies outside the clip.')
    return [max(0.,min(b,end)-max(a,start))/(b-a) for a,b in zip(edges,edges[1:])]


def decode_interval(scores,edges,event_present=True):
    if len(edges)!=len(scores)+1:raise ValueError('Frame scores and time bins must match.')
    if not event_present:return None
    # Maximum scoring contiguous interval, weighted by real presentation time.
    best=running=0.;first=0;chosen=None
    for i,score in enumerate(scores):
        value=float(score)*(edges[i+1]-edges[i])
        if running<=0:running=value;first=i
        else:running+=value
        if running>best:best=running;chosen=[edges[first],edges[i+1]]
    return chosen


def fit_scaler(values):
    return values.mean(0),values.std(0,unbiased=False).clamp_min(.01)


def scale(values,scaler):return ((values-scaler[0])/scaler[1]).clamp(-10,10)


def fit_ridge(values,targets,weights,alpha=RIDGE):
    import torch
    augmented=torch.cat([values,torch.ones(len(values),1)],dim=1)
    weighted=augmented*weights[:,None]
    penalty=torch.eye(augmented.shape[1])*alpha;penalty[-1,-1]=1e-6
    return torch.linalg.solve(augmented.T@weighted+penalty,weighted.T@targets)


def predict_ridge(values,coefficients):return values@coefficients[:-1]+coefficients[-1]


def balanced_weights(targets):
    # Soft temporal occupancy is legal supervision, not a new normal-video label.
    positive=targets.sum();negative=(1-targets).sum()
    if float(positive)<=0 or float(negative)<=0:raise ValueError('Both event and no-event supervision are required.')
    return targets*(len(targets)/(2*positive))+(1-targets)*(len(targets)/(2*negative))


def clip_features(projected):
    import torch
    return torch.cat([projected.mean(0),projected.std(0,unbiased=False),
                      (projected[1:]-projected[:-1]).abs().mean(0)])


def frame_features(projected,times,duration):
    import torch,math
    delta=torch.cat([torch.zeros_like(projected[:1]),projected[1:]-projected[:-1]])
    position=torch.tensor([t/duration for t in times],dtype=torch.float32)[:,None]
    return torch.cat([projected,projected-projected.mean(0),delta,position,
                      torch.full_like(position,math.log1p(duration))],dim=1)


def summarize(predictions):
    events=[p for p in predictions if p['has_violation']];normal=[p for p in predictions if not p['has_violation']]
    detected=sum(p['predicted_event'] for p in events);tn=sum(not p['predicted_event'] for p in normal)
    mean=lambda key:sum(p[key] for p in events)/max(1,len(events))
    return dict(videos=len(predictions),event_videos=len(events),normal_videos=len(normal),
        event_detections=detected,event_misses=len(events)-detected,normal_false_alarms=len(normal)-tn,
        binary_correct=detected+tn,balanced_accuracy=.5*(detected/max(1,len(events))+tn/max(1,len(normal))),
        normal_false_intervals=sum(p['predicted_interval'] is not None for p in normal),
        event_mean_temporal_iou=mean('temporal_iou'),ungated_event_mean_temporal_iou=mean('ungated_temporal_iou'),
        training_prior_event_mean_temporal_iou=mean('prior_temporal_iou'),
        gated_training_prior_event_mean_temporal_iou=mean('gated_prior_temporal_iou'),
        full_clip_event_mean_temporal_iou=mean('full_clip_temporal_iou'),
        recall_at_iou={str(t):sum(p['temporal_iou']>=t for p in events)/max(1,len(events)) for t in (.3,.5,.7)})


def prepare_data():
    original=read(SOURCE/'data_summary.json')
    for path,expected in original['inputs_sha256'].items():
        if digest(path)!=expected:raise ValueError('Supplied input changed: '+path)
    data={split:rows(SOURCE/(split+'.jsonl')) for split in ('train','validation')}
    seen=set();forbidden=set()
    for split in ('test','development'):
        forbidden.update(r['source_video_sha256'] for r in rows(SOURCE/(split+'.jsonl')))
    for split,rs in data.items():
        historical={r['source_video_sha256'] for r in rows(SDP/'SDP-sama/multiturn_8b_v2'/(split+'.jsonl'))}
        for r in rs:
            sha=r['source_video_sha256']
            if sha in seen or sha in forbidden or sha not in historical or r['split']!=split or not r['sampling_eligible']:
                raise ValueError('Source overlap or invalid split.')
            if r['annotation_source']!='user_supplied_groundtruth':raise ValueError('Only supplied ground truth is allowed.')
            seen.add(sha)
    dataset={video_id(r['video_id']):r for r in read(SDP/'SDP-sama/dataset.json')['videos']}
    timelines,_=resolved_timelines(SOURCE,dataset)
    paths=[SOURCE/'data_summary.json',SOURCE/'train.jsonl',SOURCE/'validation.jsonl',SOURCE/'video_timeline_audit.json',SOURCE/'decoded_timeline_checks.json']
    design=dict(schema='sama-frozen-event-head-cpu-v1',input_sha256={str(p):digest(p) for p in paths},
        training_videos=len(data['train']),validation_videos=len(data['validation']),random_projection_dimensions=DIMENSIONS,
        seed=SEED,ridge_alpha=RIDGE,presence_threshold=0.,frame_score_threshold=0.,
        window_decode='maximum weighted contiguous sum using source PTS bin widths',
        feature_question='Which traffic violation, if any, occurs?',
        preprocessing_fit_on_training_only=True,hyperparameters_fixed_before_validation=True,
        original_splits_preserved=True,test_used=False,development_used=False,groundtruth_boundaries_in_model_inputs=False,
        model='Separate linear presence and interval heads on frozen original SAMA-8B frame features.',
        language_model_weights_changed=False,mask_model_weights_changed=False,category_classifier_trained=False,
        cuda_used=False,cpu_threads=1,production_approved=False)
    path=OUT/'design.json'
    if path.exists() and read(path)!=design:raise ValueError('Existing CPU event-head design differs; use a new version.')
    save_json(path,design)
    return data,timelines,design


def main():
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True);STORAGE.mkdir(exist_ok=True)
    if torch.cuda.is_initialized():raise ValueError('This diagnostic must remain CPU only.')
    started=time.monotonic();data,timelines,design=prepare_data()
    generator=torch.Generator().manual_seed(SEED);projection=None;features=[];manifest=[]
    records=data['train']+data['validation'];n=len(data['train'])
    for number,row in enumerate(records,1):
        progress('Reading frozen SAMA features on CPU',video=row['video_id'],video_index=number,videos=len(records))
        source=OLD_FEATURES/('sama_'+row['video_id'].replace('.','_')+'.turn2.pt')
        item=torch.load(source,map_location='cpu')
        if item['recipe']!=RECIPE or item['source_sha256']!=row['source_video_sha256'] or item['question']!=design['feature_question']:
            raise ValueError('Stale or mismatched frozen feature cache.')
        visual=item['visual']
        if visual.ndim!=2 or visual.shape[0]!=1312 or not torch.isfinite(visual).all():raise ValueError('Expected finite native frame features.')
        latent=visual[1280:].float()
        if projection is None:projection=torch.randn(latent.shape[1],DIMENSIONS,generator=generator)/DIMENSIONS**.5
        latent=torch.nn.functional.normalize(latent,dim=1)@projection
        timeline=timelines[row['video_id']];indices=sample_indices(row['frame_count'])
        if len(indices)!=len(latent):raise ValueError('Frame features do not match source sampling.')
        times=[float(timeline['times'][i]) for i in indices]
        duration=float(max(t+d for t,d in zip(timeline['times'],timeline['durations'])))
        edges=timeline_edges(times,duration);target=torch.tensor(occupancy(edges,row['bounded_interval_seconds']))
        features.append(dict(row=row,times=times,edges=edges,duration=duration,target=target,
            frame=frame_features(latent,times,duration),clip=clip_features(latent)))
        manifest.append(dict(video_id=row['video_id'],split=row['split'],source_sha256=row['source_video_sha256'],
            feature_path=str(source),feature_sha256=digest(source),frame_indices=indices,frame_seconds=times,
            frames=32,reference_interval=row['bounded_interval_seconds']))
        del item,visual,latent
        fd=os.open(source,os.O_RDONLY)
        try:os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
        finally:os.close(fd)
    progress('Fitting two small heads on training sources only')
    clip=torch.stack([f['clip'] for f in features]);clip_scaler=fit_scaler(clip[:n]);clip=scale(clip,clip_scaler)
    frame=torch.cat([f['frame'] for f in features]);frame_scaler=fit_scaler(frame[:n*32]);frame=scale(frame,frame_scaler)
    clip_y=torch.tensor([float(f['row']['has_violation']) for f in features[:n]])
    frame_y=torch.cat([f['target'] for f in features[:n]])
    clip_model=fit_ridge(clip[:n],clip_y*2-1,balanced_weights(clip_y))
    frame_model=fit_ridge(frame[:n*32],frame_y*2-1,balanced_weights(frame_y))
    # Positional prior is fitted on train intervals, with no appearance input.
    starts=torch.tensor([f['row']['bounded_interval_seconds'][0]/f['duration'] for f in features[:n] if f['row']['has_violation']])
    ends=torch.tensor([f['row']['bounded_interval_seconds'][1]/f['duration'] for f in features[:n] if f['row']['has_violation']])
    prior=[float(starts.median()),float(ends.median())]
    checkpoint=STORAGE/'heads.pt';temporary=checkpoint.with_suffix('.partial')
    torch.save(dict(projection=projection,clip_scaler=clip_scaler,frame_scaler=frame_scaler,
        clip_model=clip_model,frame_model=frame_model,relative_interval_prior=prior,design=design),temporary);temporary.replace(checkpoint)
    scores=predict_ridge(clip,clip_model);frame_scores=predict_ridge(frame,frame_model).reshape(len(features),32)
    if not torch.isfinite(scores).all() or not torch.isfinite(frame_scores).all():raise ValueError('Non-finite head predictions.')
    predictions=[]
    for i,f in enumerate(features[n:],n):
        row=f['row'];present=bool(scores[i]>0);ungated=decode_interval(frame_scores[i].tolist(),f['edges'])
        interval=ungated if present else None;reference=row['bounded_interval_seconds']
        prior_interval=[prior[0]*f['duration'],prior[1]*f['duration']]
        predictions.append(dict(video_id=row['video_id'],has_violation=row['has_violation'],reference_interval=reference,
            predicted_event=present,presence_score=float(scores[i]),predicted_interval=interval,ungated_interval=ungated,
            prior_interval=prior_interval,frame_scores=frame_scores[i].tolist(),frame_time_edges=f['edges'],
            temporal_iou=interval_iou(interval,reference),ungated_temporal_iou=interval_iou(ungated,reference),
            prior_temporal_iou=interval_iou(prior_interval,reference),
            gated_prior_temporal_iou=interval_iou(prior_interval if present else None,reference),
            full_clip_temporal_iou=interval_iou([0.,f['duration']],reference)))
    stats=summarize(predictions)
    v6=read(SDP/'SDP-sama/multiturn_8b_v7/validation_step_0000.json')
    comparison=dict(event_detection_not_worse=stats['event_detections']>=v6['event_detection_correct'],
        timing_not_worse=stats['event_mean_temporal_iou']>=v6['event_mean_temporal_iou'],
        fewer_normal_false_alarms=stats['normal_false_alarms']<v6['normal_category_false_positives'],
        exceeds_full_clip_timing_baseline=stats['event_mean_temporal_iou']>stats['full_clip_event_mean_temporal_iou'],
        exceeds_training_prior_with_same_presence_gate=stats['event_mean_temporal_iou']>stats['gated_training_prior_event_mean_temporal_iou'])
    result=dict(technical_checks_passed=True,**stats,comparisons=comparison,predictions=predictions,
        training_sources=n,normal_training_sources=int((clip_y==0).sum()),relative_interval_prior=prior,
        seconds=round(time.monotonic()-started,1),cuda_used=torch.cuda.is_initialized(),cpu_threads=1,
        checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),design_sha256=digest(OUT/'design.json'),
        language_model_changed=False,category_classifier_trained=False,application_updated=False,test_used=False,production_approved=False,
        scope='Separate frozen-feature diagnostic on reused validation data, not an improved SAMA chat model or independent test result.',
        limitations=['Only five normal training sources and two normal validation sources.',
                    'Presence scores are uncalibrated ridge outputs, not probabilities.',
                    'Outside-interval frame labels mean no annotated event, not proof of safe driving.',
                    'Full-video temporal tokens include global context; this is offline localization, not causal real-time detection.'])
    save_json(OUT/'feature_manifest.json',dict(records=manifest))
    save_json(OUT/'results.json',result)
    esc=lambda x:html.escape(str(x))
    table=''.join('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in [p['video_id'],'Event' if p['has_violation'] else 'Normal',
        'Event' if p['predicted_event'] else 'No event',p['reference_interval'],p['predicted_interval'],f"{p['temporal_iou']:.1%}"] )+'</tr>' for p in predictions)
    page='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>CPU event-head diagnostic</title><style>body{font:16px system-ui;max-width:1150px;margin:35px auto;padding:0 20px;line-height:1.6}table{border-collapse:collapse}td,th{border:1px solid #ccd;padding:9px}aside{background:#fff2cf;padding:15px}</style><h1>Frozen SAMA event and timing heads</h1><aside>Separate CPU diagnostic. The SAMA language model and SHAHEEN were not changed. Reused validation data cannot establish independent reliability.</aside><p>122 training videos and 15 validation videos. Fixed 64-dimensional random projection and ridge alpha 1, with all scaling and priors fitted on training clips only. No threshold or hyperparameter tuning on validation.</p><pre>'''+esc(json.dumps(stats,indent=2))+'''</pre><p>Temporal labels supervise annotated event intervals only; frames outside them are not newly labelled normal-driving videos. Scores are not calibrated probabilities. The feature encoder sees the full clip.</p><table><tr><th>Video</th><th>Reference</th><th>Presence prediction</th><th>Reference interval</th><th>Predicted interval</th><th>Timing IoU</th></tr>'''+table+'''</table><p><a href="results.json">Full results and baseline comparisons</a></p>'''
    (OUT/'report.html').write_text(page)
    progress('CPU event-head diagnostic complete',metrics=stats)
    print(json.dumps({k:v for k,v in result.items() if k not in ('predictions','limitations')},indent=2))


if __name__=='__main__':main()
