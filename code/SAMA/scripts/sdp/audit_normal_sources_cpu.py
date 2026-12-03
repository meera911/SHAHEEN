#!/usr/bin/env python3
"""Read-only archive inventory; similar frame hashes never prove independence."""
import hashlib
import json
import os
from pathlib import Path
import re

os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS']='threads;1'

SDP=Path(__file__).resolve().parents[3]
OUT=SDP/'SDP-sama/event_head_cpu_v1/normal_source_audit.json'


def digest(path):
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def fingerprint(path):
    import cv2
    import numpy as np
    cv2.setNumThreads(1)
    cap=cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():raise ValueError('Cannot open source: '+str(path))
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
        frame_indices=sorted(set(int((count-1)*f) for f in (0.,.5,.9)))
        samples=[]
        for index in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,frame=cap.read()
            if not ok:raise ValueError('Cannot sample source frame.')
            gray=cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),(32,32),interpolation=cv2.INTER_AREA)
            dct=cv2.dct(gray.astype(np.float32))[:8,:8].flatten();bits=dct>np.median(dct[1:]);bits[0]=False
            samples.append(dict(requested_frame=index,perceptual_hash=''.join('1' if b else '0' for b in bits),
                                reduced_frame_sha256=hashlib.sha256(gray.tobytes()).hexdigest()))
        return dict(reported_frames=count,reported_fps=fps,samples=samples)
    finally:cap.release()


def main():
    rows=[json.loads(s) for s in (SDP/'SDP-sama/temporal_groundtruth_v1/all_annotations.jsonl').read_text().splitlines()]
    known={r['source_video_sha256']:r for r in rows if r.get('source_video_sha256')}
    archive=SDP/'SDP/SDP/SDP-Dataset';inventory=[];new=[]
    for path in sorted(archive.iterdir()):
        if not path.is_file() or not re.match(r'^\s*(18|19|20)\s*\.',path.name):continue
        sha=digest(path);match=known.get(sha)
        inventory.append(dict(path=str(path),sha256=sha,exact_match_video=match['video_id'] if match else None,
                              exact_match_split=match.get('split') if match else None))
        if match is None:new.append(path)
    normal=[r for r in rows if r.get('video_available') and not r['has_violation']]
    references=[dict(video_id=r['video_id'],split=r['split'],path=r['video'],fingerprint=fingerprint(Path(r['video']))) for r in normal]
    candidates=[]
    for path in new:
        value=fingerprint(path);compared=[]
        for ref in references:
            distances=[sum(a!=b for a,b in zip(x['perceptual_hash'],y['perceptual_hash']))
                       for x in value['samples'] for y in ref['fingerprint']['samples']]
            exact=sum(x['reduced_frame_sha256']==y['reduced_frame_sha256']
                      for x in value['samples'] for y in ref['fingerprint']['samples'])
            compared.append(dict(video_id=ref['video_id'],split=ref['split'],minimum_64bit_hash_distance=min(distances),
                                 equal_reduced_frame_pairs=exact))
        compared.sort(key=lambda r:r['minimum_64bit_hash_distance'])
        candidates.append(dict(path=str(path),sha256=digest(path),fingerprint=value,comparisons=compared,
            included_in_training=False,status='requires content and split-overlap review before use'))
    report=dict(archive=str(archive),archive_normal_files=len(inventory),byte_identical_known_files=len(inventory)-len(new),
        new_byte_variants=len(new),inventory=inventory,candidates=candidates,reference_fingerprints=references,
        cuda_used=False,cpu_threads=1,source_files_modified=False,labels_modified=False,training_sources_added=False,
        limitation='Perceptual hashes measure visual similarity only. Neither a match nor a mismatch establishes distinct events or safe split assignment.')
    OUT.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('inventory','reference_fingerprints','candidates')},indent=2))
    for c in candidates:
        print(json.dumps(dict(path=c['path'],reported_frames=c['fingerprint']['reported_frames'],nearest=c['comparisons'][:3])))


if __name__=='__main__':main()
