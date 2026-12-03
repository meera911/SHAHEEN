#!/usr/bin/env python3
"""CPU-only feature sanity and nearest-source probe; no model inference or training."""
import collections
import json
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='1'

from finetune_sama_8b import ROOT, cache_path, rows
from test_sama_videos import save_json


def main():
    import numpy as np
    import torch
    torch.set_num_threads(2)
    train,validation=rows('train'),rows('validation')
    features=[];metadata=[];norms=[]
    for row in train+validation:
        item=torch.load(cache_path(row,2),map_location='cpu')
        visual=item['visual'].float()
        assert torch.isfinite(visual).all()
        assert item['source_sha256']==row['source_video_sha256']
        assert item['question']==row['messages'][4]['content']
        dense=visual[:1280].reshape(5,256,-1)
        temporal=visual[1280:]
        feature=torch.cat([dense.mean((0,1)),dense.mean(1).std(0),temporal.mean(0),temporal.std(0)]).numpy()
        features.append(feature);metadata.append(dict(video_id=row['video_id'],class_id=row['class_id'],split=row['split']))
        norms.append(float(visual.norm()))
    x=np.stack(features);n=len(train)
    # Relative scale is fit only to training vectors. The probe is not a deployed classifier.
    mean=x[:n].mean(0);scale=x[:n].std(0).clip(.01)
    z=(x-mean)/scale;z/=np.linalg.norm(z,axis=1,keepdims=True).clip(1e-8)
    similarity=z[n:]@z[:n].T
    predictions=[]
    for index,row in enumerate(validation):
        nearest=int(similarity[index].argmax())
        predictions.append(dict(video_id=row['video_id'],reference=row['class_id'],nearest_video=train[nearest]['video_id'],
            predicted=train[nearest]['class_id'],cosine=float(similarity[index,nearest])))
    output=ROOT/'diagnostics_v1';output.mkdir(exist_ok=True)
    report=dict(cuda_used=False,feature_files=len(features),feature_norm_min=min(norms),feature_norm_max=max(norms),
        all_features_finite=True,probe='Nearest training source using pooled frozen visual features; informational only',
        correct=sum(r['reference']==r['predicted'] for r in predictions),validation_videos=len(validation),predictions=predictions)
    save_json(output/'feature_audit.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='predictions'},indent=2))


if __name__=='__main__':main()
