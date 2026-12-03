"""Screen reserved views for visual overlap with ancestor and planned training sources."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
import reviewed_pilot_contract as pilot
import evaluate_reviewed_transfer as transfer
from test_sama_videos import save_json

OUT=pilot.SDP/'SDP-sama/shoulder_camera_pairs_8b_v2'
RESERVE=('5.1','5.5')
ADDED=('5.6','19.1','5.8','5.9','19.2')


def snapshots(row):
    cap=cv2.VideoCapture(row['video']);result=[]
    try:
        for frac in [.08,.48,.88]:
            cap.set(cv2.CAP_PROP_POS_FRAMES,round((row['frame_count']-1)*frac))
            ok,im=cap.read()
            if not ok:raise ValueError(row['video_id'])
            result.append(cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(480,270)))
    finally:cap.release()
    return result


def compare(a,b,matcher):
    ap,ad=a;bp,bd=b
    if ad is None or bd is None or len(bd)<2:return (0,0)
    # Distribution over the image helps reject broadcaster logos and a single matching vehicle.
    matches=[x for pair in matcher.knnMatch(ad,bd,k=2) if len(pair)==2 for x,y in [pair] if x.distance<.72*y.distance]
    if len(matches)<8:return (0,0)
    src=np.float32([ap[x.queryIdx].pt for x in matches]);dst=np.float32([bp[x.trainIdx].pt for x in matches])
    mat,inliers=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=3)
    if mat is None:return (0,0)
    pts=src[inliers.ravel().astype(bool)]
    cells=len(set((int(x//96),int(y//90)) for x,y in pts))
    return (len(pts),cells)


def main():
    cv2.setNumThreads(1);cv2.setRNGSeed(43)
    detector=cv2.SIFT_create(nfeatures=600);matcher=cv2.BFMatcher(cv2.NORM_L2)
    rows={r['video_id']:r for r in pilot.rows(transfer.TEMPORAL/'all_annotations.jsonl')}
    train=set(r['video_id'] for r in pilot.rows(transfer.V6/'train.jsonl'))|set(pilot.IDS)|set(ADDED)
    if train.intersection(RESERVE):raise ValueError('Source overlap')
    keys=sorted(train,key=lambda k:tuple(map(int,k.split('.'))))+list(RESERVE)
    features={};sheet=Image.new('RGB',(180*6,124*((len(keys)+5)//6)),'#15202a');draw=ImageDraw.Draw(sheet)
    for i,k in enumerate(keys):
        images=snapshots(rows[k]);features[k]=[detector.detectAndCompute(im,None) for im in images]
        x=i%6*180;y=i//6*124;sheet.paste(Image.fromarray(images[1]).resize((178,100)),(x,y));draw.text((x+3,y+103),k,fill='white')
    OUT.mkdir(exist_ok=True);sheet.save(OUT/'camera_review.jpg',quality=84)
    comparisons=[]
    for test in RESERVE:
        for ref in sorted(train|set(RESERVE)-{test}):
            metric=[compare(a,b,matcher) for a in features[test] for b in features[ref]]
            n,c=max(metric,key=lambda nc:(nc[1],nc[0]))
            comparisons.append(dict(reserved=test,reference=ref,most_spread_inliers=n,grid_cells=c,
                                    flag=any(n>=15 and c>=5 for n,c in metric)))
    # A known same-camera pair serves as a positive control for the screen.
    control=[compare(a,b,matcher) for a in features['5.6'] for b in features['19.1']]
    best=max(control,key=lambda x:(x[1],x[0]))
    save_json(OUT/'camera_audit.json',dict(sources={k:rows[k]['source_video_sha256'] for k in keys},train_and_ancestors=sorted(train),
                  reserve=list(RESERVE),comparisons=comparisons,known_same_camera=dict(sources=['5.6','19.1'],inliers=best[0],cells=best[1]),
                  limitation='Cameras are grouped by reviewed road layout and image geometry. Shared physical camera IDs are unavailable. Sparse-frame matching can miss different zooms, edits or a pan.'))
    print('Review flags',[(c['reserved'],c['reference'],c['most_spread_inliers'],c['grid_cells']) for c in comparisons if c['flag']],'control',best)


if __name__=='__main__':main()
