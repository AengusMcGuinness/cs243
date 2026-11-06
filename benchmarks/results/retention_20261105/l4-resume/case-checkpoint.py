#!/home/ubuntu/cs243-venv/bin/python
import json
import os
from pathlib import Path
import sys
import shutil
import tarfile
import boto3
from botocore.config import Config

directory=Path(sys.argv[1]).resolve()
root=Path('/home/ubuntu/results')
relative=directory.relative_to(root)
archive=Path('/tmp/cs243-case-checkpoint.tar.gz')
host=Path('/home/ubuntu/results/bootstrap-l4-resume/execution-host.json')
if host.is_file() and host.resolve() != (directory/'execution-host.json').resolve():
    shutil.copy2(host,directory/'execution-host.json')
with tarfile.open(archive,'w:gz',compresslevel=1) as bundle:
    bundle.add(directory,arcname=str(relative))
    for parent in directory.parents:
        if not parent.is_relative_to(root):
            break
        for name in ['plan.json','EXPERIMENT.json','SHARED_BASELINE.json','HOST_BOUNDARY.json']:
            path=parent/name
            if path.is_file():
                bundle.add(path,arcname=str(path.relative_to(root)))
key='runs/retention-20261105/l4-resume/cases/'+str(relative)+'.tar.gz'
s3=boto3.client('s3',region_name='us-east-1',config=Config(connect_timeout=10,read_timeout=120,retries={'mode':'standard','total_max_attempts':4}))
s3.upload_file(str(archive),'cs243-hybrid-060795944533-us-east-1',key)
print(json.dumps({'checkpoint':key,'bytes':archive.stat().st_size}),flush=True)
