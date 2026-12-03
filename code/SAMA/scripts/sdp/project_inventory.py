#!/usr/bin/env python3
"""Bounded, read-only inventory of native masks and missing source footage."""
import json
import os
from pathlib import Path
import re
import zipfile

SDP=Path(__file__).resolve().parents[3]
OUT=SDP/'reports/shaheen/final_delivery_20261201'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    dataset=json.loads((SDP/'SDP-sama/dataset.json').read_text())['videos'];models={}
    for suffix in ('4b','8b'):
        complete=targets=pngs=0;problems=[]
        for row in dataset:
            root=SDP/'SDP-sama'/('full_masks_'+suffix)/row['video_id'];meta=root/'result.json'
            valid=meta.is_file() and json.loads(meta.read_text()).get('state')=='complete'
            count=0
            for track in row['tracks']:
                folder=root/('track_'+str(track))
                actual=sum(1 for p in folder.iterdir() if re.fullmatch(r'frame_\d+\.png',p.name)) if folder.is_dir() else 0
                count+=actual;targets+=1
                if actual!=row['frame_count']:valid=False;problems.append(dict(video_id=row['video_id'],track=track,expected=row['frame_count'],actual=actual))
            pngs+=count
            if not (root/'overlay.mp4').is_file():valid=False;problems.append(dict(video_id=row['video_id'],issue='missing overlay'))
            complete+=bool(valid)
        models[suffix]=dict(complete_videos=complete,source_videos=len(dataset),targets=targets,native_mask_pngs=pngs,problems=problems)
    missing=('5.14','14.11');candidates=[]
    def matches(name):
        compact=re.sub(r'\s+','',name)
        return [key for key in missing if re.search(r'(?<!\d)'+re.escape(key)+r'(?!\d)',compact)]
    for root in (SDP/'SDP-Dataset',SDP/'SDP-videos-boxing',SDP/'SDP/SDP'):
        for path in root.rglob('*'):
            if path.is_file() and path.suffix.lower() in ('.mp4','.mov','.avi','.mkv') and not path.name.startswith('._'):
                for key in matches(str(path.relative_to(root))):candidates.append(dict(video_id=key,path=str(path)))
    for archive in SDP.glob('*.zip'):
        with zipfile.ZipFile(archive) as source:
            for item in source.infolist():
                if not item.is_dir() and Path(item.filename).suffix.lower() in ('.mp4','.mov','.avi','.mkv') and not Path(item.filename).name.startswith('._'):
                    for key in matches(item.filename):candidates.append(dict(video_id=key,archive=str(archive),member=item.filename))
    result=dict(native_masks=models,missing_source_ids=list(missing),recovery_candidates=candidates,
        cuda_used=False,source_files_modified=False,annotations_modified=False,
        note='File coverage verification only; native segmentation accuracy is not measured against human pixel masks.')
    (OUT/'inventory.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
