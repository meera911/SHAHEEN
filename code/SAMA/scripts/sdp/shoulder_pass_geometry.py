"""Measure persistent shoulder overlap and relative passing motion from vehicle masks."""
import argparse
import json
import math
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from shoulder_vehicle_tracks import digest, extract, vehicle_model
from test_sama_videos import save_json

# Positions are mapped into the calibration frame before longitudinal comparisons.
OVERLAP = .15
MIN_SAMPLES = 3


def check_calibration(c):
    if c.get('side') not in ('left','right') or c.get('direction') not in ('up','down'):
        raise ValueError('Select a shoulder side and traffic direction')
    lines = []
    for name in ('edge','outer'):
        pts = c.get(name)
        if not isinstance(pts,list) or not 2 <= len(pts) <= 20:
            raise ValueError('Each boundary needs two to twenty points')
        if any(not isinstance(v,list) or len(v)!=2 or any(type(f) not in (float,int) or not math.isfinite(f) or not 0<=f<=1 for f in v) for v in pts):
            raise ValueError('Boundary points must lie inside the frame')
        a = np.array(pts,dtype=float)
        if min(np.diff(a[:,1]))<=0:
            raise ValueError('Place points from the top of the image toward the bottom')
        lines.append(a)
    a,b=lines
    y1=max(a[0,1],b[0,1]); y2=min(a[-1,1],b[-1,1])
    if y2-y1<.1:
        raise ValueError('Both boundaries must cover the same visible stretch of road')
    ys=sorted({y1,y2,*[y for y in np.r_[a[:,1],b[:,1]] if y1<=y<=y2]})
    gap=np.interp(ys,a[:,1],a[:,0])-np.interp(ys,b[:,1],b[:,0])
    if min(gap if c['side']=='left' else -gap)<=0:
        raise ValueError('The outer boundary must stay on the selected shoulder side')


def background(image,vehicles):
    mask=np.full(image.shape,255,dtype=np.uint8)
    for v in vehicles:
        x,y,r,b=v['box'];cv2.rectangle(mask,(x-4,y-4),(r+4,b+4),0,-1)
    return mask


def registration(ref,current,points,mask):
    """Register frame zero to current RGB, rejecting weak or localized background matches."""
    if points is None or len(points)<10:return None
    opts=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,20,.03))
    forward,good,_=cv2.calcOpticalFlowPyrLK(ref,current,points,None,**opts)
    if forward is None:return None
    back,valid,_=cv2.calcOpticalFlowPyrLK(current,ref,forward,None,**opts)
    if back is None:return None
    orig=points.reshape(-1,2);now=forward.reshape(-1,2)
    h,w=ref.shape
    keep=(good.ravel()>0)&(valid.ravel()>0)&(np.linalg.norm(orig-back.reshape(-1,2),axis=1)<1.5)
    keep &= np.isfinite(now).all(axis=1)&(now[:,0]>=0)&(now[:,0]<w)&(now[:,1]>=0)&(now[:,1]<h)
    orig=orig[keep];now=now[keep]
    if len(now)<10:return None
    stationary=mask[now[:,1].astype(int),now[:,0].astype(int)]>0
    orig=orig[stationary];now=now[stationary]
    if len(now)<10:return None
    matrix,support=cv2.estimateAffinePartial2D(orig,now,method=cv2.RANSAC,ransacReprojThreshold=2.5)
    if matrix is None:return None
    matches=orig[support.ravel().astype(bool)]
    if len(matches)<10 or len(matches)<.5*len(orig):return None
    cells=np.unique((matches/np.array([w/5,h/4])).astype(int),axis=0)
    if len(cells)<4 or np.ptp(matches[:,1])<.18*h or np.ptp(matches[:,0])<.15*w:return None
    scale=np.hypot(matrix[0,0],matrix[0,1])
    if not .65<=scale<=1.55 or abs(matrix[1,0])>.2:return None
    return matrix


def calibrated_rows(path, raw, calibration):
    check_calibration(calibration)
    if raw['source_sha']!=digest(path):
        raise ValueError('Vehicle tracks belong to a different video')
    w,h=raw['size']
    edge,outer=[np.array(calibration[k])*[w,h] for k in ('edge','outer')]
    top=max(edge[0,1],outer[0,1]); bottom=min(edge[-1,1],outer[-1,1])
    rows=[]
    cap=cv2.VideoCapture(str(path))
    try:
        cursor=0
        for obs in raw['observations']:
            i=obs['frame']
            while cursor<=i:
                if not cap.grab():raise ValueError('Video ended during camera registration')
                cursor+=1
            ok,src=cap.retrieve()
            if not ok:raise ValueError('Missing registration frame')
            gray=cv2.cvtColor(cv2.resize(src,(w,h),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
            mask=background(gray,obs['vehicles'])
            if i==0:
                ref=gray
                points=cv2.goodFeaturesToTrack(gray,maxCorners=550,qualityLevel=.008,minDistance=7,mask=mask)
                mat=np.eye(2,3)
            else:
                mat=registration(ref,gray,points,mask)
            row=dict(frame=i,aligned=mat is not None,vehicles=[])
            rows.append(row)
            if mat is None:continue
            row['transform']=mat.round(5).tolist()
            inv=cv2.invertAffineTransform(mat)
            for obj in obs['vehicles']:
                x,y,r=obj['base']
                (l,yl),(right,yr)=np.array([[x,y,1],[r,y,1]])@inv.T
                yy=(yl+yr)/2
                if not top<=yy<=bottom or right<=l:continue
                e=np.interp(yy,edge[:,1],edge[:,0]);o=np.interp(yy,outer[:,1],outer[:,0])
                lower,upper=sorted([e,o])
                share=max(0,min(right,upper)-max(l,lower))/(right-l)
                center=(l+right)/2
                lane=(center>e if calibration['side']=='left' else center<e)
                x1,y1,x2,y2=obj['box']
                a=np.hypot(inv[0,0],inv[0,1])
                row['vehicles'].append(dict(track=obj['track'],x=round(center,2),y=round(yy,2),height=round((y2-y1)*a,2),
                    width=round((x2-x1)*a,2),overlap=round(share,4),lane=bool(lane and share<OVERLAP)))
    finally:
        cap.release()
    return rows


def runs(samples,stride):
    result=[]
    for frame,obj in samples:
        if not result or frame-result[-1][-1][0]!=stride:result.append([])
        result[-1].append((frame,obj))
    return [r for r in result if len(r)>=MIN_SAMPLES]


def summarize(rows, direction, fps, stride):
    sign=-1 if direction=='up' else 1
    shoulder={}; by_frame={}
    for row in rows:
        by_frame[row['frame']]={o['track']:o for o in row['vehicles']}
        for o in row['vehicles']:
            if o['overlap']>=OVERLAP:
                shoulder.setdefault(o['track'],[]).append((row['frame'],o))
    incursions=[];passes=[]
    for actor,seq in shoulder.items():
        for run in runs(seq,stride):
            peak=max(run,key=lambda pair:pair[1]['overlap'])
            incursions.append(dict(actor=actor,first=run[0][0],last=run[-1][0],evidence=peak[0],peak_overlap=peak[1]['overlap']))
            peers={}
            for frame,obj in run:
                for k,other in by_frame[frame].items():
                    if k==actor or not other['lane']:continue
                    mean_w=(obj['width']+other['width'])/2
                    if abs(obj['x']-other['x'])>3*mean_w:continue
                    mean_h=(obj['height']+other['height'])/2
                    lead=sign*(obj['y']-other['y'])/mean_h
                    peers.setdefault(k,[]).append((frame,(lead,obj['y'],other['y'],mean_h)))
            for peer,obs in peers.items():
                for aligned in runs(obs,stride):
                    crossed=None
                    for (i,(before,a0,b0,h0)),(j,(after,a1,b1,h1)) in combinations(aligned,2):
                        scale=(h0+h1)/2
                        if (j-i>=2*stride and before<=-.06 and after>=.06 and after-before>=.35
                                and sign*(a1-a0)>=.10*scale and sign*(b1-b0)>=-.15*scale):
                            crossed=dict(actor=actor,peer=peer,first=i,last=j,evidence=j,initial_lead=round(before,3),final_lead=round(after,3))
                            break
                    if crossed:passes.append(crossed)
    n=len(rows);aligned=sum(r['aligned'] for r in rows);tracked=sum(bool(r['vehicles']) for r in rows)
    enough=n>=MIN_SAMPLES and aligned>=.6*n and tracked>=max(MIN_SAMPLES,.4*n)
    state='pass_candidate' if passes else 'shoulder_occupancy' if incursions else 'no_pass_observed' if enough else 'insufficient_evidence'
    return dict(state=state,samples=n,aligned=aligned,with_vehicles=tracked,stride=stride,fps=fps,incursions=incursions,passes=passes)


def analyze(video, calibration, raw=None):
    check_calibration(calibration)
    raw=raw if raw is not None else extract(video,vehicle_model())
    rows=calibrated_rows(video,raw,calibration)
    return summarize(rows,calibration['direction'],raw['fps'],raw['stride']), rows, raw


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path);parser.add_argument('calibration',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args()
    calibration=json.loads(args.calibration.read_text())
    result,_,_=analyze(args.video,calibration)
    save_json(args.output,result)
    print(result['state'])
