#!/usr/bin/env python3
"""Bounded, annotation-assisted vehicle crop diagnostic; never a deployment approval."""
import argparse
import collections
import gc
import hashlib
import html
import json
import math
import os
import sys
import time
from pathlib import Path

from resume_work import GPU_UUID,SDP
from finetune_sama_8b import MODEL,STORAGE as ORIGINAL,RECIPE
from finetune_8b_v2_pilot import OUT as SPLITS,category_menu
from test_sama_videos import save_json

OUT=SDP/'SDP-sama/region_probe_8b'
STORAGE=Path('/media/basit/Backup Plus/SDP-training/SAMA_8B_REGION_PROBE')
ROI_RECIPE='manual-box-union-per-frame-pad1.6-minwidth0.30-native32-dense5-v1'
FULL_TRAINING=False


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def progress(stage,**values):
    OUT.mkdir(exist_ok=True)
    save_json(OUT/'worker_progress.json',dict(stage=stage,updated_at=time.time(),annotation_assisted=True,**values))


def crop_rectangle(boxes,width,height):
    """Keep every annotated target and context, clamping the crop inside the source."""
    if width<=0 or height<=0:raise ValueError('Invalid source dimensions')
    if not boxes:return (0,0,width,height)
    for box in boxes:
        if len(box)!=4 or not all(math.isfinite(value) for value in box) or not (0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height):
            raise ValueError('Invalid scaled box')
    left=min(box[0] for box in boxes);right=max(box[2] for box in boxes)
    top=min(box[1] for box in boxes);bottom=max(box[3] for box in boxes)
    aspect=width/height
    crop_width=min(width,max(width*.30,(right-left)*1.6,(bottom-top)*1.6*aspect))
    crop_height=crop_width/aspect
    x=max(0,min((left+right-crop_width)/2,width-crop_width))
    y=max(0,min((top+bottom-crop_height)/2,height-crop_height))
    return math.floor(x),math.floor(y),min(width,math.ceil(x+crop_width)),min(height,math.ceil(y+crop_height))


def pool_visual(visual):
    import torch
    if visual.ndim!=2 or visual.shape[0]!=1312:raise ValueError('Expected 32 temporal and five dense frames.')
    if not torch.isfinite(visual).all():raise ValueError('Non-finite visual features')
    dense=visual[:1280].float().reshape(5,256,-1);temporal=visual[1280:].float()
    return torch.cat([dense.mean((0,1)),dense.mean(1).std(0),temporal.mean(0),temporal.std(0)])


def prepare():
    OUT.mkdir(exist_ok=True);STORAGE.mkdir(parents=True,exist_ok=True)
    full={split:[json.loads(line) for line in (SPLITS/(split+'.jsonl')).read_text().splitlines()] for split in ['train','validation']}
    groups=collections.defaultdict(list)
    for row in full['train']:groups[row['class_id']].append(row)
    selected=[]
    for category,rows in sorted(groups.items()):
        ordered=sorted(rows,key=lambda row:hashlib.sha256(('roi-probe-v1:'+row['source_video_sha256']).encode()).hexdigest())
        selected.extend(ordered if FULL_TRAINING else ordered[:3])
    records=selected+full['validation']
    if {r['source_video_sha256'] for r in selected}&{r['source_video_sha256'] for r in full['validation']}:raise ValueError('Source leakage')
    dataset={''.join(row['video_id'].split()):row for row in json.loads((SDP/'SDP-sama/dataset.json').read_text())['videos']}
    for row in records:
        source=dataset[''.join(row['video_id'].split())]
        row.update(width=source['width'],height=source['height'],boxes=source['boxes'],boxes_sha256=digest(source['boxes']))
        if row['frame_count']<32:raise ValueError('This diagnostic requires at least 32 source frames.')
    plan=dict(recipe=ROI_RECIPE,model='Original frozen SAMA-8B; no language adapter',
        scope='Oracle annotation-assisted development diagnostic; not automatic or independent test accuracy',
        training_sources=len(selected),validation_sources=len(full['validation']),max_training_sources_per_class=None if FULL_TRAINING else 3,
        classes=dict(collections.Counter(row['class_id'] for row in selected)),
        prior_test_set_reused=False,boxes_used_for_cropping=True,event_intervals_supplied=False,
        frame_selection='32 uniform full-video frames; full-frame fallback when no target box is present',
        label_input='Same generic question for all clips; no reference answers supplied to the visual encoder',
        classification_probes=['nearest source','class centroid','balanced kernel ridge, alpha=1'],
        representations=['whole frame','vehicle crop','whole frame plus vehicle crop'],deployment_approved=False,records=records)
    keys=['id','video_id','video','split','class_id','frame_count','width','height','source_video_sha256','boxes','boxes_sha256']
    recorded=dict(plan,records=[{key:row[key] for key in keys} for row in records])
    signature=hashlib.sha256(json.dumps(recorded,sort_keys=True).encode()).hexdigest()
    path=OUT/'plan.json'
    if path.exists():
        previous=json.loads(path.read_text())
        if 'signature' not in previous:
            previous=dict(previous,records=[{key:row[key] for key in keys} for row in previous['records']])
            previous['signature']=hashlib.sha256(json.dumps(previous,sort_keys=True).encode()).hexdigest()
        if previous['signature']!=signature:raise ValueError('The crop experiment inputs changed; use a separate output folder.')
    save_json(path,dict(recorded,signature=signature))
    return plan


def cache():
    import torch
    import numpy as np
    from run_sama import load_runtime,parse_args,read_frames
    sys.path.insert(0,str(SDP))
    from generate_box_masks import load_boxes
    plan=prepare()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID or torch.cuda.device_count()!=1:raise ValueError('Physical GPU 1 only')
    progress('Loading frozen 8B visual encoder for vehicle-crop diagnostic')
    model,_=load_runtime(parse_args(['--model',str(MODEL),'--load-in-4bit']))
    # No language generation or language training is needed for this diagnostic.
    language=model.language_model;model.language_model=None;del language
    # Q-former mask projections also run dummy inputs on the unmasked branch.
    for name in ['grounding_encoder','text_hidden_fcs']:
        module=getattr(model,name,None)
        if module is not None:module.to('cpu')
    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    question='Which traffic violation, if any, occurs?'
    started=time.monotonic()
    with torch.inference_mode():
        for index,row in enumerate(plan['records'],1):
            destination=STORAGE/(row['id']+'.pt')
            if destination.exists():
                saved=torch.load(destination,map_location='cpu')
                if saved['source_sha256']!=row['source_video_sha256'] or saved['boxes_sha256']!=row['boxes_sha256'] or saved['recipe']!=ROI_RECIPE:
                    raise ValueError('Stale crop cache: '+row['video_id'])
                continue
            progress('Caching annotation-assisted vehicle features',video=row['video_id'],video_index=index,videos=len(plan['records']))
            if digest(row['video'])!=row['source_video_sha256'] or digest(row['boxes'])!=row['boxes_sha256']:raise ValueError('A diagnostic source changed')
            global_item=torch.load(ORIGINAL/'features'/(row['id']+'.turn2.pt'),map_location='cpu')
            assert global_item['recipe']==RECIPE and global_item['source_sha256']==row['source_video_sha256'] and global_item['question']==question
            global_vector=pool_visual(global_item['visual']);del global_item
            annotation_width,annotation_height,boxes=load_boxes(Path(row['boxes']))
            sx,sy=row['width']/annotation_width,row['height']/annotation_height
            indices=sorted(set(np.linspace(0,row['frame_count']-1,32).round().astype(int).tolist()))
            crops=[]
            for frame in indices:
                scaled=[tuple(value*(sx if position%2==0 else sy) for position,value in enumerate(box.xyxy)) for box in boxes.get(frame,[])]
                crops.append(crop_rectangle(scaled,row['width'],row['height']))
            images=read_frames(row['video'],indices)
            cropped=[image.crop(rectangle) for image,rectangle in zip(images,crops)]
            pixels=torch.stack([model.transformer(image) for image in cropped]).to('cuda',dtype=torch.float16)
            features=torch.cat([model.extract_feature(batch) for batch in pixels.split(2)],dim=0)
            temporal=model.spatial_temporal_token_generation(features,[[question]],[32],None,None,None,None,None)
            dense=np.linspace(0,31,5).round().astype(int).tolist()
            visual=torch.cat([features[dense].flatten(0,1),temporal[0].reshape(-1,features.shape[-1])],dim=0)
            roi_vector=pool_visual(visual).cpu()
            save=dict(recipe=ROI_RECIPE,source_sha256=row['source_video_sha256'],boxes_sha256=row['boxes_sha256'],
                global_vector=global_vector,roi_vector=roi_vector,indices=indices,crops=crops,
                mean_crop_area=sum((right-left)*(bottom-top)/(row['width']*row['height']) for left,top,right,bottom in crops)/32)
            temporary=destination.with_suffix('.partial');torch.save(save,temporary);temporary.replace(destination)
            if row['split']=='validation' and int(row['class_id'][-2:]) in [1,6,18,19]:preview(row,indices,images,cropped)
            del images,cropped,pixels,features,temporal,visual,roi_vector
            gc.collect();torch.cuda.empty_cache()
    summary=dict(passed=True,clips=len(plan['records']),recipe=ROI_RECIPE,annotation_assisted=True,
        peak_gpu_mb=round(torch.cuda.max_memory_allocated()/1024**2),seconds=round(time.monotonic()-started),
        language_model_released_before_extraction=True,prior_test_set_reused=False)
    save_json(OUT/'cache_result.json',summary);print(json.dumps(summary,indent=2))


def preview(row,indices,images,cropped):
    from PIL import Image,ImageDraw
    sheet=Image.new('RGB',(1280,460),'white');draw=ImageDraw.Draw(sheet)
    draw.text((8,6),row['video_id']+' | annotation-assisted crops; not event timestamps',fill='black')
    for column,index in enumerate([0,10,21,31]):
        for line,source in enumerate([images[index],cropped[index]]):
            tile=source.copy();tile.thumbnail((320,190));x=column*320;y=30+line*215
            sheet.paste(tile,(x,y));draw.text((x+4,y+193),('source' if line==0 else 'manual-box crop')+' frame '+str(indices[index]),fill='black')
    sheet.save(OUT/(row['id']+'.jpg'),quality=88)


def score():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    torch.set_num_threads(2)
    plan=prepare();vectors=[];roi=[];areas=[]
    for row in plan['records']:
        item=torch.load(STORAGE/(row['id']+'.pt'),map_location='cpu')
        assert item['recipe']==ROI_RECIPE and item['source_sha256']==row['source_video_sha256'] and item['boxes_sha256']==row['boxes_sha256']
        vectors.append(item['global_vector']);roi.append(item['roi_vector']);areas.append(item['mean_crop_area'])
    whole=torch.stack(vectors);region=torch.stack(roi);n=plan['training_sources']
    labels=torch.tensor([int(row['class_id'][-2:])-1 for row in plan['records'][:n]])
    counts=torch.bincount(labels,minlength=20);weights=n/(20*counts[labels].float());results={}
    for representation,x in [('whole frame',whole),('vehicle crop',region),('whole frame plus vehicle crop',torch.cat([whole,region],dim=1))]:
        mean=x[:n].mean(0);scale=x[:n].std(0,unbiased=False).clamp_min(.01)
        z=torch.nn.functional.normalize((x-mean)/scale,dim=1);train,val=z[:n],z[n:]
        similarity=val@train.T;nearest=similarity.argmax(1)
        centroids=torch.nn.functional.normalize(torch.stack([train[labels==category].mean(0) for category in range(20)]),dim=1)
        dual=torch.linalg.solve(train@train.T+torch.diag(1/weights),torch.nn.functional.one_hot(labels,20).float())
        for name,predicted in [('nearest source',labels[nearest]),('class centroid',(val@centroids.T).argmax(1)),('balanced kernel ridge, alpha=1',(similarity@dual).argmax(1))]:
            predictions=[dict(video_id=row['video_id'],reference=row['class_id'],predicted=f'SDP-{int(predicted[index])+1:02d}') for index,row in enumerate(plan['records'][n:])]
            normal=[row for row in predictions if int(row['reference'][-2:])>=18]
            results[representation+' / '+name]=dict(correct=sum(p['reference']==p['predicted'] for p in predictions),videos=len(predictions),
                normal_false_positives=sum(int(p['predicted'][-2:])<18 for p in normal),normal_videos=len(normal),predictions=predictions)
    result=dict(passed=True,scope=plan['scope'],training_sources=n,validation_sources=plan['validation_sources'],representations=3,classification_probes=3,
        annotation_assisted=True,prior_test_set_reused=False,preprocessing_fit_on_training_only=True,deployment_approved=False,
        mean_crop_area=sum(areas)/len(areas),results=results)
    save_json(OUT/'results.json',result)
    esc=lambda value:html.escape(str(value))
    text='<!doctype html><meta charset="utf-8"><title>SAMA-8B vehicle crop diagnostic</title><style>body{font:16px system-ui;max-width:1100px;margin:40px auto}td,th{padding:10px;border:1px solid #ccd}table{border-collapse:collapse}aside{padding:16px;background:#fff0c8}img{max-width:100%}</style><h1>SAMA-8B vehicle crop diagnostic</h1><aside>'+esc(plan['scope'])+'. Manual boxes identify targets. No event interval or automatic vehicle selection is inferred. The previously tested 14-video set is not reused here.</aside><p>Identical '+str(n)+' training and '+str(plan['validation_sources'])+' validation sources for each representation. Mean crop area: '+str(round(100*result['mean_crop_area'],1))+'% of the original frame.</p><table><tr><th>Representation / probe</th><th>Category matches</th><th>Normal clips flagged</th></tr>'
    for name,value in results.items():text+='<tr><td>'+esc(name)+'</td><td>'+str(value['correct'])+'/'+str(value['videos'])+'</td><td>'+str(value['normal_false_positives'])+'/'+str(value['normal_videos'])+'</td></tr>'
    text+='</table><p>Validation comparisons are developmental. Source-byte separation does not rule out shared camera backgrounds or overlapping footage. Two normal validation clips cannot establish a reliable false-positive rate.</p>'
    names=dict(line.split(': ',1) for line in category_menu().splitlines())
    head='balanced kernel ridge, alpha=1'
    compared=[results[name+' / '+head]['predictions'] for name in ['whole frame','vehicle crop','whole frame plus vehicle crop']]
    text+='<h2>Matched per-video comparison: fixed balanced ridge probe</h2><table><tr><th>Video</th><th>Reference</th><th>Whole frame</th><th>Vehicle crop</th><th>Combined</th></tr>'
    for index,row in enumerate(compared[0]):
        values=[row['video_id'],names[row['reference']]]+[names[variant[index]['predicted']] for variant in compared]
        text+='<tr>'+''.join('<td>'+esc(value)+'</td>' for value in values)+'</tr>'
    text+='</table>'
    for path in sorted(OUT.glob('*.jpg')):text+='<h2>'+esc(path.stem)+'</h2><img src="'+esc(path.name)+'" alt="Original frames and manually assisted crops">'
    (OUT/'report.html').write_text(text)
    progress('Annotation-assisted crop diagnostic complete',results={key:{k:v for k,v in value.items() if k!='predictions'} for key,value in results.items()})
    print(json.dumps({key:{k:v for k,v in value.items() if k!='predictions'} for key,value in results.items()},indent=2))


def main():
    global OUT,FULL_TRAINING
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',choices=['prepare','cache','score'],required=True)
    parser.add_argument('--full-training',action='store_true')
    args=parser.parse_args()
    FULL_TRAINING=args.full_training
    if args.full_training:OUT=SDP/'SDP-sama/region_probe_8b_full'
    if args.stage=='prepare':
        plan=prepare();print(json.dumps({key:value for key,value in plan.items() if key!='records'},indent=2))
    elif args.stage=='cache':cache()
    else:score()


if __name__=='__main__':
    try:main()
    except Exception as exc:
        progress('Failed',error=str(exc));raise
