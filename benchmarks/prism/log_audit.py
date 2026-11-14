"""Surface runtime errors separately from expected retraction and teardown logs.

This is a review aid, not a proof that a run is correct. Unknown errors require
inspection; request/token/controller audits remain separate validation gates.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re


def review(path):
    path=Path(path);data=path.read_bytes();lines=data.decode(errors='replace').splitlines()
    counts=collections.Counter();unknown=[];known=[]
    cleanup_seen=False
    for i,line in enumerate(lines):
        if 'GPUScheduler GPU' in line and 'cleanup completed' in line:
            cleanup_seen=True
        match=re.search(r'Decode out of memory happened\. #retracted_reqs: (\d+)',line)
        if match:
            counts['native_decode_retraction_events']+=1
            counts['native_decode_retracted_requests']+=int(match.group(1))
            continue
        if re.match(r'^FileNotFoundError: .*No such file or directory: \'/ipc_',line):
            context='\n'.join(lines[max(0,i-14):i])
            if 'PageAllocator.__del__' in context and 'shared_memory.py' in context:
                counts['ignored_shared_memory_double_unlink']+=1
                known.append({'line':i+1,'category':'ignored_shared_memory_double_unlink'})
                continue
        if line=='ValueError: I/O operation on closed file.' and cleanup_seen:
            counts['closed_stream_after_scheduler_cleanup']+=1
            known.append({'line':i+1,'category':'closed_stream_after_scheduler_cleanup'})
            continue
        if (line in ("AttributeError: 'NoneType' object has no attribute 'seek'",
                     "AttributeError: 'NoneType' object has no attribute 'readline'") and cleanup_seen
                and 'redis/_parsers/' in '\n'.join(lines[max(0,i-6):i])):
            counts['closed_redis_buffer_after_scheduler_cleanup']+=1
            known.append({'line':i+1,'category':'closed_redis_buffer_after_scheduler_cleanup'})
            continue
        if 'Error during cleanup: asyncio.run() cannot be called from a running event loop' in line:
            counts['upstream_async_cleanup_error']+=1
            known.append({'line':i+1,'category':'upstream_async_cleanup_error'})
            continue
        if 'Error shutting down token_to_kv_pool: kv_allocator' in line:
            counts['inactive_pool_shutdown_attribute_error']+=1
            known.append({'line':i+1,'category':'inactive_pool_shutdown_attribute_error'})
            continue
        if (re.match(r'^[A-Za-z_.]*(?:Error|Exception):',line)
            or 'CUDA error:' in line or 'CUDA out of memory' in line):
            unknown.append({'line':i+1,'text':line})
    return {'case':path.parent.name,'log_sha256':hashlib.sha256(data).hexdigest(),
            'counts':dict(counts),'known_diagnostics':known,'unclassified_error_lines':unknown,
            'scope':'Terminal exception/CUDA-error scan plus native retraction counts; not exhaustive log or correctness validation'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('roots',type=Path,nargs='+');p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();records=[]
    for root in args.roots:
        for path in sorted(root.glob('*/server.log')):
            if path.with_name('summary.json').exists():records.append(review(path))
    result={'cases':records,'unclassified_error_lines':sum(len(r['unclassified_error_lines']) for r in records),
            'caveat':'Known destructor/cleanup exceptions remain documented, not silently removed. Native decode retraction is a backend recovery mechanism, not a fatal CUDA allocation failure.'}
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'cases':len(records),'unclassified_error_lines':result['unclassified_error_lines']}))


if __name__=='__main__':main()
