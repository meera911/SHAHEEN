#!/usr/bin/env python3
"""Package the local SHAHEEN application/tools, excluding all private data and weights."""
import hashlib
import json
import os
import subprocess
import tarfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT.parent/'reports/shaheen'


def main():
    os.nice(19)
    files=sorted({path for folder in [ROOT/'cctvgpt',ROOT/'scripts/sdp'] for path in folder.rglob('*')
        if path.is_file() and not any(part in {'var','__pycache__','.pytest_cache'} for part in path.relative_to(folder).parts)})
    manifest=dict(created_at=datetime.now(ZoneInfo('Asia/Dubai')).isoformat(),
        scope='SHAHEEN application and SDP tools; apply to the recorded SAMA checkout. '
            'Model weights, videos, masks and the private application workspace are stored separately.',
        upstream_sama_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        application_url='http://127.0.0.1:8787',start_command='./cctvgpt/run.sh',project_quality_complete=False,
        entries=[dict(path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in files])
    OUT.mkdir(parents=True,exist_ok=True)
    manifest_path=OUT/'source_manifest.json';manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    archive=OUT/('SHAHEEN_application_'+datetime.now(ZoneInfo('Asia/Dubai')).strftime('%Y%m%d')+'.tar.gz')
    temporary=archive.with_suffix('.partial')
    with tarfile.open(temporary,'w:gz',compresslevel=4) as tar:
        for path in files:tar.add(path,arcname=str(path.relative_to(ROOT)),recursive=False)
        for path in [manifest_path,OUT/'handover.txt']:
            if path.is_file():tar.add(path,arcname=path.name,recursive=False)
    with tarfile.open(temporary,'r:gz') as tar:
        assert not any('/var/' in name or '__pycache__' in name for name in tar.getnames())
        for entry in manifest['entries']:
            if hashlib.sha256(tar.extractfile(entry['path']).read()).hexdigest()!=entry['sha256']:
                raise ValueError('Packaged file hash mismatch: '+entry['path'])
    temporary.replace(archive)
    summary=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        source_files=len(files),all_archived_source_hashes_verified=True,private_workspace_included=False,
        model_weights_included=False,upstream_sama_commit=manifest['upstream_sama_commit'])
    (OUT/'source_bundle.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
