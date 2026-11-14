"""Offline resource evidence; sampled GPU activity is not a bottleneck classifier."""
import collections
import json
from pathlib import Path

from benchmarks.prism.metrics import percentile


def distribution(values):
    return {'samples':len(values),'p50':percentile(values,.5),
            'p95':percentile(values,.95),'max':max(values,default=None)}


def inflight(rows, duration):
    """Include dispatched failures; reject-before-dispatch rows occupy no slot."""
    changes=collections.defaultdict(int)
    for row in rows:
        if 'sent_s' not in row:
            continue
        start=max(0,row['sent_s']);stop=min(duration,row['end_s'])
        if stop<=start:
            continue
        changes[start]+=1;changes[stop]-=1
    count=peak=0;last=area=0.0
    for moment,delta in sorted(changes.items()):
        area+=count*(moment-last);count+=delta;last=moment;peak=max(peak,count)
    return {'peak':peak,'time_mean':area/duration if duration else None,
            'scope':'Dispatched HTTP requests including queue time, not GPU-running batch size'}


def audit(path,case,requests,events,offered_duration):
    path=Path(path);clock=path/'requests.replay.json'
    if not clock.exists():return None
    epoch=json.loads(clock.read_text())['wall_epoch_s']
    elapsed=max([offered_duration]+[r.get('end_s',0) for r in requests])
    windows={'offering':offered_duration,'including_drain':elapsed}
    memory=path/'memory.jsonl'
    rows=[json.loads(line) for line in memory.open()] if memory.exists() else []
    out={'sampling':'GPU memory/utilization about every 0.5 s; unweighted sample percentiles',
         'caveat':'GPU utilization indicates activity, not compute-vs-memory bottlenecks. Engine samples are per process, not simultaneous aggregate batches.',
         'windows':{}}
    for label,duration in windows.items():
        gpus=collections.defaultdict(lambda:collections.defaultdict(list))
        for row in rows:
            if row.get('gpu_query_exit')!=0 or not 0<=row['wall_s']-epoch<=duration:continue
            for line in row['gpu_csv']:
                index,_,used,total,util=[s.strip() for s in line.split(',')]
                if int(index)>=case['gpus']:continue
                gpus[index]['memory_used_gib'].append(float(used)/1024)
                gpus[index]['utilization_percent'].append(float(util))
                gpus[index]['device_memory_gib'].append(float(total)/1024)
        models=collections.defaultdict(lambda:collections.defaultdict(list));counts=collections.Counter()
        for event in events:
            if not 0<=event['wall_s']-epoch<=duration:continue
            counts[event['kind']]+=1
            if event['kind']=='engine_queue':
                model=models[event['model']]
                for key in ('running','waiting'):model[key].append(event[key])
                if event.get('live_token_counter_valid'):
                    model['live_kv_gib'].append(event['used_kv_bytes']/2**30)
        out['windows'][label]={
            'duration_s':duration,'http_inflight':inflight(requests,duration),
            'gpus':{g:{key:distribution(vals) for key,vals in v.items()} for g,v in gpus.items()},
            'per_model_engine_samples':{m:{key:distribution(vals) for key,vals in v.items()} for m,v in models.items()},
            'residency_activations_excluding_warmup':counts['controlled_residency'],
            'residency_releases':counts['controlled_release'],
            'idle_evictions':counts['paper_idle_eviction']}
    return out
