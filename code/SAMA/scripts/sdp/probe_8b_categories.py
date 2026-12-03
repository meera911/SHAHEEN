#!/usr/bin/env python3
"""CPU-only category probes of immutable SAMA-8B visual features; no app deployment."""
import collections
import hashlib
import html
import json
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='1'

from finetune_sama_8b import STORAGE, RECIPE
from finetune_8b_v2_pilot import OUT, category_menu
from test_sama_videos import save_json

DEST=OUT/'category_probe'


def metrics(predictions):
    normal=[row for row in predictions if row['reference']>=18]
    return dict(correct=sum(row['reference']==row['predicted'] for row in predictions),videos=len(predictions),
        normal_videos=len(normal),normal_false_positives=sum(row['predicted']<18 for row in normal),
        distinct_predictions=len({row['predicted'] for row in predictions}))


def pooled_features(visual):
    import torch
    if visual.ndim!=2 or visual.shape[0]!=1312:
        raise ValueError('Expected the audited 32-frame/five-dense-frame recipe.')
    if not torch.isfinite(visual).all():raise ValueError('Non-finite visual features')
    dense=visual[:1280].float().reshape(5,256,-1)
    temporal=visual[1280:].float()
    return torch.cat([dense.mean((0,1)),dense.mean(1).std(0),temporal.mean(0),temporal.std(0)])


def fit_preprocessing(training):
    """Fit scale on training sources alone, then normalize each sample."""
    mean=training.mean(0)
    scale=training.std(0,unbiased=False).clamp_min(.01)
    return mean,scale


def transform(values,mean,scale):
    import torch
    return torch.nn.functional.normalize((values-mean)/scale,dim=1)


def main():
    import torch
    torch.set_num_threads(2)
    DEST.mkdir(exist_ok=True)
    # The fresh test split is deliberately not read by this diagnostic.
    splits={name:[json.loads(line) for line in (OUT/(name+'.jsonl')).read_text().splitlines()]
        for name in ['train','validation']}
    assert not {row['source_video_sha256'] for row in splits['train']}&{row['source_video_sha256'] for row in splits['validation']}
    question={row['messages'][4]['content'].replace('<video>\n','') for rows in splits.values() for row in rows}
    if len(question)!=1:raise ValueError('Category features must use an identical generic question for every class.')
    vectors=[];metadata=[]
    for split,rows in splits.items():
        for row in rows:
            path=STORAGE/'features'/(row['id']+'.turn2.pt')
            item=torch.load(path,map_location='cpu')
            assert item['recipe']==RECIPE and item['source_sha256']==row['source_video_sha256'] and item['question'] in question
            vectors.append(pooled_features(item['visual']));metadata.append(dict(id=row['id'],video_id=row['video_id'],split=split,
                source_sha256=row['source_video_sha256'],class_id=int(row['class_id'][-2:])))
    x=torch.stack(vectors);n=len(splits['train']);raw=x[:n]
    mean,scale=fit_preprocessing(raw);x=transform(x,mean,scale);train,val=x[:n],x[n:]
    labels=torch.tensor([row['class_id']-1 for row in metadata[:n]])
    classes=torch.arange(20)
    counts=torch.bincount(labels,minlength=20)
    if not counts.all():raise ValueError('Training split must represent all 20 categories.')
    centroids=torch.stack([train[labels==category].mean(0) for category in classes])
    centroids=torch.nn.functional.normalize(centroids,dim=1)
    similarity=val@train.T
    nearest=similarity.argmax(1)
    weights=n/(20*counts[labels].float())
    # Three fixed, prespecified probes; no search over hyperparameters or test videos.
    kernel=train@train.T
    dual=torch.linalg.solve(kernel+torch.diag(1/weights),torch.nn.functional.one_hot(labels,20).float())
    candidate_scores={
        'nearest_source':None,
        'class_centroid':val@centroids.T,
        'balanced_kernel_ridge_alpha_1':similarity@dual,
    }
    results={}
    for name,scores in candidate_scores.items():
        predicted=labels[nearest] if scores is None else scores.argmax(1)
        rows=[]
        for index,source in enumerate(metadata[n:]):
            rows.append(dict(video_id=source['video_id'],reference=source['class_id'],predicted=int(predicted[index])+1,
                nearest_training_video=metadata[int(nearest[index])]['video_id'],
                nearest_cosine=float(similarity[index,nearest[index]])))
        results[name]=dict(**metrics(rows),predictions=rows)
    training_digest=hashlib.sha256(json.dumps(metadata[:n],sort_keys=True).encode()).hexdigest()
    checkpoint=DEST/'diagnostic_head.pt'
    torch.save(dict(recipe=RECIPE,training_digest=training_digest,mean=mean,scale=scale,
        train_features=train,train_labels=labels,centroids=centroids,dual=dual,training_metadata=metadata[:n],
        deployment_approved=False,calibrated_probabilities=False),checkpoint)
    report=dict(scope='Development diagnostic on 15 validation videos, not independent test accuracy',
        cuda_used=False,cpu_threads=2,training_videos=n,validation_videos=len(val),fresh_test_opened=False,
        preprocessing_fit_on_training_only=True,identical_generic_question=True,source_hashes_disjoint=True,
        feature_recipe='16,384 pooled mean/std visual dimensions; original frozen SAMA-8B features',
        checkpoint=str(checkpoint),deployment_approved=False,calibrated_probabilities=False,
        limitations=['Byte-disjoint sources may share camera backgrounds or overlapping footage.',
            'Two normal validation videos cannot establish a dependable false-positive rate.',
            'Some rare categories have no independent validation examples.',
            'No temporal or target-vehicle supervision is inferred by this diagnostic.'],results=results)
    save_json(DEST/'results.json',report)
    names=dict(line.split(': ',1) for line in category_menu().splitlines())
    escape=lambda text:html.escape(str(text))
    body='<!doctype html><meta charset="utf-8"><title>SAMA-8B visual category probe</title><style>body{font:16px system-ui;max-width:1200px;margin:40px auto}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:8px}</style><h1>SAMA-8B visual category probe</h1><p>'+escape(report['scope'])+'. CPU only; no SHAHEEN deployment. No test videos were opened.</p>'
    for name,result in results.items():
        body+='<h2>'+escape(name)+'</h2><p>'+str(result['correct'])+'/'+str(result['videos'])+' correct; normal false positives: '+str(result['normal_false_positives'])+'/'+str(result['normal_videos'])+'</p><table><tr><th>Video</th><th>Reference</th><th>Prediction</th><th>Nearest training source</th></tr>'
        for row in result['predictions']:
            body+='<tr>'+''.join('<td>'+escape(value)+'</td>' for value in [row['video_id'],names[f"SDP-{row['reference']:02d}"],names[f"SDP-{row['predicted']:02d}"],row['nearest_training_video']])+'</tr>'
        body+='</table>'
    body+='<h2>Limits</h2><ul>'+''.join('<li>'+escape(line)+'</li>' for line in report['limitations'])+'</ul>'
    (DEST/'report.html').write_text(body)
    print(json.dumps({name:{k:v for k,v in value.items() if k!='predictions'} for name,value in results.items()},indent=2))


if __name__=='__main__':main()
