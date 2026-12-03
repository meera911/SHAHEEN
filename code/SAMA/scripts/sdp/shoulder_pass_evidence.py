"""Render vehicle outlines, comparison track and calibrated shoulder for an evidence frame."""
import cv2
import numpy as np


def overlay(video,raw,rows,calibration,frame,event):
    cap=cv2.VideoCapture(str(video))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,img=cap.read()
    finally:cap.release()
    if not ok:raise ValueError('Cannot render the requested evidence frame')
    w,h=raw['size'];img=cv2.resize(img,(w,h))
    row=next(r for r in rows if r['frame']==frame)
    mat=np.array(row.get('transform',[]))
    if mat.size:
        for line,color in [('edge',(0,244,255)),('outer',(219,157,84)),('lane_limit',(190,130,210))]:
            if not calibration.get(line):continue
            pts=np.array(calibration[line])*[w,h]
            pts=cv2.transform(pts.reshape(-1,1,2),mat).round().astype('int32')
            cv2.polylines(img,[pts],False,color,2)
    vehicles=next(r['vehicles'] for r in raw['observations'] if r['frame']==frame)
    for v in vehicles:
        color=(47,160,254) if v['track']==event.get('actor') else (233,184,25) if v['track']==event.get('peer') else (106,216,142)
        cv2.polylines(img,[np.array(v['outline'],dtype='int32')],True,color,2)
        x,y,r=v['base'];cv2.line(img,(x,y),(r,y),color,1)
        cv2.putText(img,str(v['track']),(v['box'][0],max(10,v['box'][1])),cv2.FONT_HERSHEY_SIMPLEX,.42,color,1,cv2.LINE_AA)
    return img
