"""Rebuild request accounting and latency metrics from the committed archives."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tarfile
import tempfile

from benchmarks.prism.adapted_report import read_case


def verify(root):
    root=Path(root);index_path=root/'index.json';index=json.loads(index_path.read_text())
    if index['rejected']:raise ValueError('Evidence index contains rejected cases')
    checked=[]
    with tempfile.TemporaryDirectory(prefix='prism-evidence-rebuild-') as temp:
        destination=Path(temp)
        for entry in index['cases']:
            archive=root/entry['archive'];data=archive.read_bytes()
            if hashlib.sha256(data).hexdigest()!=entry['archive_sha256']:
                raise ValueError('Archive digest mismatch: '+entry['case'])
            with tarfile.open(archive) as tar:
                members=tar.getmembers()
                names={f"{entry['case']}/{name}" for name in entry['files']}
                if len(members)!=len(names) or {m.name for m in members}!=names or not all(m.isfile() for m in members):
                    raise ValueError('Archive member list differs from manifest')
                for member in members:
                    content=tar.extractfile(member).read();record=entry['files'][Path(member.name).name]
                    if len(content)!=record['bytes'] or hashlib.sha256(content).hexdigest()!=record['sha256']:
                        raise ValueError('Archived file differs from manifest: '+member.name)
                tar.extractall(destination,filter='data')
            case=read_case(destination/entry['case'])
            if case is None:raise ValueError('Archived case has no completed summary')
            for key in ('request_sha256','materialized_plan_sha256'):
                if case['audit'][key]!=entry[key]:raise ValueError('Rebuilt identity mismatch: '+key)
            saved=json.loads((case['path']/'summary.json').read_text())
            differences=[]
            for key,value in saved.items():
                actual=case['summary'][key]
                if isinstance(value,(int,float)) and not isinstance(value,bool):
                    matches=isinstance(actual,(int,float)) and math.isclose(actual,value,rel_tol=1e-12,abs_tol=1e-12)
                else:matches=actual==value
                if not matches:differences.append(key)
            if differences:raise ValueError(f"Archived summary not reproducible: {entry['case']}: {differences}")
            checked.append({'case':entry['case'],'offered':case['summary']['offered'],
                            'successful_token_timelines':case['audit']['successful_token_timestamps_verified'],
                            'summary_fields_recomputed':len(saved)})
    return {'status':'passed','index_sha256':hashlib.sha256(index_path.read_bytes()).hexdigest(),
            'cases_rebuilt':len(checked),'successful_token_timelines':sum(c['successful_token_timelines'] for c in checked),
            'cases':checked,'archived_raw_request_hashes_verified':True,
            'summary_numeric_tolerance':1e-12,
            'scope':'Every archive/member digest checked, extracted into a fresh directory, independently audited, and every saved summary field recomputed from raw records'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();result=verify(args.root)
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('status','cases_rebuilt','successful_token_timelines')}))


if __name__=='__main__':main()
