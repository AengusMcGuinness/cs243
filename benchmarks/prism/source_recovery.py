"""Map archived harness hashes to reachable Git blobs or preserved source bytes."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile


def recover(evidence,ancillary):
    evidence=Path(evidence);ancillary=Path(ancillary)
    index=json.loads((evidence/'index.json').read_text());wanted=collections.Counter()
    without=[]
    for case in index['cases']:
        name='harness-sha256.json'
        if name not in case['files']:
            without.append(case['case']);continue
        with tarfile.open(evidence/case['archive']) as tar:
            data=tar.extractfile(case['case']+'/'+name).read()
        if hashlib.sha256(data).hexdigest()!=case['files'][name]['sha256']:
            raise ValueError('Source manifest checksum mismatch')
        for name,digest in json.loads(data).items():wanted[name,digest]+=1
    listing=subprocess.check_output(['git','rev-list','--objects','--all','--','benchmarks/prism'],text=True)
    objects={}
    for line in listing.splitlines():
        oid,_,path=line.partition(' ')
        if path.startswith('benchmarks/prism/') and path.endswith('.py'):
            objects[oid]=path
    raw=subprocess.check_output(['git','cat-file','--batch'],input=('\n'.join(objects)+'\n').encode())
    position=0;available={}
    for oid,path in objects.items():
        end=raw.index(b'\n',position);header=raw[position:end].decode().split()
        if header[0]!=oid or header[1]!='blob':raise ValueError('Unexpected Git object response')
        size=int(header[2]);data=raw[end+1:end+1+size];position=end+1+size+1
        available[Path(path).name,hashlib.sha256(data).hexdigest()]={'git_blob':oid,'path':path}
    with tarfile.open(ancillary) as tar:
        for member in tar.getmembers():
            if member.isfile():
                data=tar.extractfile(member).read()
                available.setdefault((Path(member.name).name,hashlib.sha256(data).hexdigest()),
                                     {'archive':ancillary.name,'member':member.name})
    rows=[];missing=[]
    for (name,digest),count in sorted(wanted.items()):
        item={'file':name,'sha256':digest,'case_count':count}
        if (name,digest) in available:rows.append({**item,**available[name,digest]})
        else:missing.append(item)
    return {'git_commit_at_audit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'evidence_index_sha256':hashlib.sha256((evidence/'index.json').read_bytes()).hexdigest(),
            'archived_cases':len(index['cases']),'source_versions':rows,'missing_source_versions':missing,
            'cases_without_harness_manifest':without,
            'ancillary_archive_sha256':hashlib.sha256(ancillary.read_bytes()).hexdigest(),
            'all_recorded_source_versions_recoverable':not missing,
            'scope':'Recorded harness source versions only; pinned submodule commits and applied upstream runtime patches are recorded separately'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',type=Path,default=Path('benchmarks/prism/results/evidence'))
    p.add_argument('--out',type=Path,default=Path('benchmarks/prism/results/runtime-provenance/harness-git-map.json'))
    p.add_argument('--ancillary',type=Path,default=Path('benchmarks/prism/results/runtime-provenance/ancillary-source.tar.gz'))
    args=p.parse_args();result=recover(args.evidence,args.ancillary)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'versions':len(result['source_versions']),'missing':result['missing_source_versions'],
                      'cases_without_harness_manifest':result['cases_without_harness_manifest']}))
    if result['missing_source_versions']:raise SystemExit(1)


if __name__=='__main__':main()
