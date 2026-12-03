"""Extract vehicle masks and short-range tracks directly from raw RGB on one CPU worker."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from test_sama_videos import save_json

COUNT_METADATA_EXTRACTOR = '797a09a7c5643d3046c201ae742717b0ccb175c4e09e6b4cc2a927014250da44'
RATE = 5
WIDTH = 640
WEIGHT_NAME = 'maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth'
VEHICLES = {3:'car',4:'motorcycle',6:'bus',8:'truck'}


def digest(path):
    h = hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):
            h.update(block)
    return h.hexdigest()


def vehicle_model():
    import torch
    from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
    torch.set_num_threads(2)
    weights = MaskRCNN_ResNet50_FPN_Weights.COCO_V1
    return maskrcnn_resnet50_fpn(weights=weights, min_size=360,max_size=640,box_score_thresh=.55,
                                 box_detections_per_img=65).cpu().eval()


def instances(model, image):
    import torch
    rgb = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    with torch.inference_mode():
        output = model([torch.from_numpy(rgb).permute(2,0,1).float().div_(255)])[0]
    vehicles = []
    for mask,label,score in zip(output['masks'],output['labels'].tolist(),output['scores'].tolist()):
        if label not in VEHICLES:
            continue
        contours,_ = cv2.findContours((mask[0].numpy()>=.5).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours,key=cv2.contourArea)
        x,y,w,h = cv2.boundingRect(contour)
        if min(w,h)<6:
            continue
        component = np.zeros((h,w),dtype='uint8')
        cv2.drawContours(component,[contour],0,1,-1,offset=(-x,-y))
        row = round(.91*(h-1))
        stripe = np.flatnonzero(component[row])
        if len(stripe)<2:
            continue
        vertices = cv2.approxPolyDP(contour,max(1,.006*cv2.arcLength(contour,True)),True).reshape(-1,2)
        vehicles.append(dict(kind=VEHICLES[label],score=round(score,3),box=[x,y,x+w,y+h],
                             base=[int(x+stripe[0]),y+row,int(x+stripe[-1])],outline=vertices.tolist()))
    return vehicles


def assign_tracks(rows):
    """Associate adjacent mask boxes using predicted displacement, scale and overlap."""
    active = {}
    next_id = 1
    for step,row in enumerate(rows):
        vehicles = row['vehicles']
        active = {k:v for k,v in active.items() if step-v[0]<=2}
        ids = list(active)
        cost = np.full((len(ids),len(vehicles)),100.0)
        for i,k in enumerate(ids):
            last,box,velocity = active[k]
            gap = step-last
            estimate = box+np.tile(velocity*gap,2)
            size = np.maximum(estimate[2:]-estimate[:2],1.)
            for j,v in enumerate(vehicles):
                b = np.array(v['box']); wh = b[2:]-b[:2]
                displacement = np.linalg.norm((b[:2]+b[2:]-estimate[:2]-estimate[2:])/(size+wh))
                scale = max(abs(np.log(wh/size)))
                overlap = np.maximum(0,np.minimum(b[2:],estimate[2:])-np.maximum(b[:2],estimate[:2])).prod()
                iou = overlap/(wh.prod()+size.prod()-overlap)
                if scale < .8 and displacement <= .95 and (gap==1 or iou>.12):
                    cost[i,j] = displacement+.5*(1-iou)+.25*scale
        for i,j in zip(*linear_sum_assignment(cost)):
            if cost[i,j]<1.35:
                vehicles[j]['track']=ids[i]
        for v in vehicles:
            if 'track' not in v:
                v['track']=next_id
                next_id+=1
            k=v['track']; b=np.array(v['box'],dtype=float)
            vel=np.zeros(2)
            if k in active:
                last,previous,_=active[k]
                vel=(b[:2]+b[2:]-previous[:2]-previous[2:])/(2*(step-last))
            active[k]=(step,b,vel)


def extract(video, model, source_sha=None):
    cv2.setNumThreads(1)
    cap=cv2.VideoCapture(str(video))
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        length=round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not (0 < fps < 300) or not length:
            raise ValueError(f'Cannot read video {video}')
        height=max(1,round(WIDTH*cap.get(cv2.CAP_PROP_FRAME_HEIGHT)/cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        stride=max(1,round(fps/RATE))
        rows=[]
        decoded=0
        while cap.grab():
            frame=decoded
            decoded+=1
            if frame%stride:continue
            ok,image=cap.retrieve()
            if not ok:raise ValueError(f'Cannot decode frame {frame}')
            image=cv2.resize(image,(WIDTH,height),interpolation=cv2.INTER_AREA)
            rows.append(dict(frame=frame,vehicles=instances(model,image)))
        if not rows or decoded < .95*length:
            raise ValueError(f'Only {decoded} of {length} declared frames decoded')
        assign_tracks(rows)
        return dict(source_sha=source_sha or digest(video),weights=WEIGHT_NAME,sampling_hz=RATE,stride=stride,
                    extractor_sha=digest(__file__),size=[WIDTH,height],frames=decoded,declared_frames=length,fps=fps,observations=rows)
    finally:
        cap.release()


def cache_sources(rows, folder):
    folder.mkdir(parents=True,exist_ok=True)
    model=None
    for key,path,sha in rows:
        if digest(path)!=sha:raise ValueError('Source video changed')
        target=folder/(key+'.json')
        if target.exists():
            cached=json.loads(target.read_text())
            if cached['source_sha']==sha and cached['extractor_sha'] in (digest(__file__),COUNT_METADATA_EXTRACTOR):continue
        if model is None:model=vehicle_model()
        result=extract(path,model,sha)
        save_json(target,result)
        print(key,len(result['observations']),'sampled frames',flush=True)
