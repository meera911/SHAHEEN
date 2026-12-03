#!/usr/bin/env python3
"""CPU-only development ablation of ordering in frozen SAMA-8B visual features."""
import collections
import html
import json
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='1'

from finetune_sama_8b import STORAGE,RECIPE
from finetune_8b_v2_pilot import OUT as SPLITS,category_menu
from region_probe_8b import pool_visual
from resume_work import SDP
from test_sama_videos import save_json

OUT=SDP/'SDP-sama/temporal_probe_8b'


def pyramid(values,levels):
    import torch
    return torch.cat([chunk.mean(0) for count in levels for chunk in torch.tensor_split(values,count,dim=0)])


def representations(visual):
    import torch
    moments=pool_visual(visual)
    temporal=visual[1280:].float()
    dense=visual[:1280].float().reshape(5,256,-1).mean(1).flatten()
    ordered=torch.cat([dense,pyramid(temporal,[1,2,4,8])])
    delta=pyramid(temporal[1:]-temporal[:-1],[1,2,4])
    return dict(moments=moments,ordered=torch.cat([moments,ordered]),deltas=torch.cat([moments,delta]))


def main():
    import torch
    torch.set_num_threads(2);OUT.mkdir(exist_ok=True)
    split={name:[json.loads(line) for line in (SPLITS/(name+'.jsonl')).read_text().splitlines()] for name in ['train','validation']}
    train,validation=split['train'],split['validation'];rows=train+validation;n=len(train)
    if {row['source_video_sha256'] for row in train}&{row['source_video_sha256'] for row in validation}:raise ValueError('Source leakage')
    vectors=collections.defaultdict(list)
    for row in rows:
        item=torch.load(STORAGE/'features'/(row['id']+'.turn2.pt'),map_location='cpu')
        if item['source_sha256']!=row['source_video_sha256'] or item['recipe']!=RECIPE or item['question']!='Which traffic violation, if any, occurs?':raise ValueError('Incompatible frozen feature cache')
        for name,vector in representations(item['visual']).items():vectors[name].append(vector)
    labels=torch.tensor([int(row['class_id'][-2:])-1 for row in train]);counts=torch.bincount(labels,minlength=20)
    weights=n/(20*counts[labels].float());results={}
    for name,values in vectors.items():
        x=torch.stack(values);mean=x[:n].mean(0);scale=x[:n].std(0,unbiased=False).clamp_min(.01)
        z=torch.nn.functional.normalize((x-mean)/scale,dim=1);fitted,held=z[:n],z[n:]
        similarities=held@fitted.T
        centroids=torch.nn.functional.normalize(torch.stack([fitted[labels==category].mean(0) for category in range(20)]),dim=1)
        dual=torch.linalg.solve(fitted@fitted.T+torch.diag(1/weights),torch.nn.functional.one_hot(labels,20).float())
        for classifier,predicted in [('nearest source',labels[similarities.argmax(1)]),('class centroid',(held@centroids.T).argmax(1)),('balanced ridge alpha 1',(similarities@dual).argmax(1))]:
            predictions=[dict(video_id=row['video_id'],reference=row['class_id'],predicted=f'SDP-{int(predicted[i])+1:02d}') for i,row in enumerate(validation)]
            normal=[row for row in predictions if int(row['reference'][-2:])>=18]
            results[name+' / '+classifier]=dict(correct=sum(row['reference']==row['predicted'] for row in predictions),videos=len(predictions),
                normal_false_positives=sum(int(row['predicted'][-2:])<18 for row in normal),normal_videos=len(normal),predictions=predictions)
    report=dict(passed=True,scope='Development diagnostic on previously used validation clips; not independent test accuracy',
        training_sources=n,validation_sources=len(validation),cuda_used=False,cpu_threads=2,manual_boxes_used=False,
        prior_test_set_reused=False,preprocessing_fit_on_training_only=True,deployment_approved=False,
        representation_definitions=dict(moments='Original pooled mean/std features',
            ordered='Moments, five ordered dense-frame means, and temporal-token means at 1/2/4/8 bins',
            deltas='Moments plus adjacent temporal-token differences pooled at 1/2/4 bins'),results=results)
    save_json(OUT/'results.json',report)
    esc=lambda value:html.escape(str(value))
    text='<!doctype html><meta charset="utf-8"><title>SAMA-8B temporal feature diagnostic</title><style>body{font:16px system-ui;max-width:1100px;margin:40px auto}td,th{padding:10px;border:1px solid #ccd}table{border-collapse:collapse}aside{padding:16px;background:#fff0c8}</style><h1>SAMA-8B temporal feature diagnostic</h1><aside>'+esc(report['scope'])+'. Frozen whole-frame features only. No new GPU work, no manual boxes, no automatic event-timing claim.</aside><p>All 122 training videos; same 15 validation videos. All scaling uses training data only. These comparisons do not reuse the previously tested 14-video set.</p><table><tr><th>Representation / classifier</th><th>Category matches</th><th>Normal clips flagged</th></tr>'
    for name,value in results.items():text+='<tr><td>'+esc(name)+'</td><td>'+str(value['correct'])+'/'+str(value['videos'])+'</td><td>'+str(value['normal_false_positives'])+'/'+str(value['normal_videos'])+'</td></tr>'
    text+='</table><p>The validation set has only two normal clips and lacks independent examples of five rare categories. Shared camera backgrounds and overlapping recordings have not been ruled out.</p>'
    (OUT/'report.html').write_text(text)
    print(json.dumps({name:{key:value for key,value in result.items() if key!='predictions'} for name,result in results.items()},indent=2))


if __name__=='__main__':main()
