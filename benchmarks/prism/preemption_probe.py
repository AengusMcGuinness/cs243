"""Real-GPU forced eviction/resume test before enabling the QLM preemption port."""
import argparse
import asyncio
import json
import time
from pathlib import Path
import urllib.request
from benchmarks.prism.baseline_campaign import environment
from benchmarks.prism.configure import command
from benchmarks.prism.controlled import configuration
from benchmarks.prism.native_baselines import atomic
from benchmarks.prism.replay import materialize,replay
from benchmarks.prism.runtime import server,prepare_runtime
from benchmarks.prism.slos import reference_slos
from benchmarks.prism.workload import ROOT


def transition(operation,model):
    data={'model_name':model,'gpu_id':0,'instance_idx':0,'preempt':True,
          'preempt_mode':'RECOMPUTE','evict_waiting_requests':True}
    if operation=='activate':
        data={k:data[k] for k in ('model_name','gpu_id','instance_idx')}
        data['memory_pool_size']=16
    req=urllib.request.Request(f'http://127.0.0.1:30000/{operation}',json.dumps(data).encode(),
                               {'Content-Type':'application/json'},method='POST')
    with urllib.request.urlopen(req,timeout=90) as response: value=json.load(response)
    if value.get('success') is not True or value.get('memory_usage') is None:
        raise RuntimeError('Lifecycle did not confirm completion')


def run(output,transport='recompute'):
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    prepare_runtime(ROOT/'prism',controlled=True)
    configs,plan=configuration(); slos=reference_slos(8)
    configs=[c for c in configs if c['model_name'] in ('model_1','model_2')]
    for i,c in enumerate(configs): c['init_placements']=[{'gpu_ids':[0],'on':i==0,'max_memory_pool_size':16}]
    path=out/'models.json';path.write_text(json.dumps(configs,indent=2)+'\n')
    env=environment(out,plan,slos,'qlm-port');env['PRISM_BASELINE_PREEMPT']='1'
    env['PRISM_BASELINE_KV_TRANSPORT']=transport
    atomic(out/'baseline-state/decision.json',{'allowed_ids':['reference','preempted','auxiliary']})
    rows=materialize([{'id':rid,'model':model,'prompt':'Hello ','input_tokens':128,
                       'output_tokens':length,'offset_s':0}
                      for rid,model,length in [('reference','model_1',1024),('preempted','model_1',1024),
                                               ('auxiliary','model_2',16)]],configs)
    async def experiment():
        await replay(rows[:1],'http://127.0.0.1:30000',slos,out/'reference.jsonl')
        events=out/'events.jsonl'
        position=events.stat().st_size
        task=asyncio.create_task(replay(rows[1:2],'http://127.0.0.1:30000',slos,out/'preempted.jsonl'))
        # replay has a one-second scheduled-start offset. Wait for observed
        # decoding, not a guessed delay that could evict an idle model.
        deadline=time.monotonic()+15
        observed=False
        while time.monotonic()<deadline and not observed:
            with events.open() as stream:
                stream.seek(position)
                while True:
                    start=stream.tell(); line=stream.readline()
                    if not line or not line.endswith('\n'):
                        position=start; break
                    event=json.loads(line)
                    if event['kind']=='paper_tokens' and event['model']=='model_1' and event['decode_tokens']>0:
                        observed=True
            if not observed: await asyncio.sleep(.05)
        if not observed: raise RuntimeError('No observed decoding before forced preemption')
        await asyncio.to_thread(transition,'deactivate','model_1')
        await asyncio.to_thread(transition,'activate','model_2')
        await replay(rows[2:],'http://127.0.0.1:30000',slos,out/'auxiliary.jsonl')
        await asyncio.to_thread(transition,'deactivate','model_2')
        await asyncio.to_thread(transition,'activate','model_1')
        await task
    with server(command(path.resolve(),1,'prism',global_scheduler=False),out,env=env): asyncio.run(experiment())
    records={name:json.loads((out/f'{name}.jsonl').read_text()) for name in ('reference','preempted','auxiliary')}
    events=[json.loads(l) for l in (out/'events.jsonl').read_text().splitlines()]
    evicted=[e for e in events if e['kind']=='baseline_request_evicted' and e['rid']=='preempted']
    resumed=[e for e in events if e['kind']=='baseline_request_resumed' and e['rid']=='preempted']
    offloaded=[e for e in events if e['kind']=='baseline_kv_offload' and e['rid']=='preempted']
    restored=[e for e in events if e['kind']=='baseline_kv_restore' and e['rid']=='preempted']
    passed=(all(r['ok'] for r in records.values()) and len(evicted)==len(resumed)==1
            and evicted[0]['generated_tokens']>0
            and evicted[0]['generated_tokens']==resumed[0]['generated_tokens']
            and records['reference']['output_ids']==records['preempted']['output_ids']
            and len(records['preempted']['server_decode_timestamps'])==1023
            and (transport!='cpu-kv' or (len(offloaded)==len(restored)==1 and offloaded[0]['tokens']==restored[0]['tokens']))
            and records['preempted']['server_timing']['prefill_finish_timestamp'] < evicted[0]['wall_s']
            < resumed[0]['wall_s'] < records['preempted']['server_timing']['finish_timestamp'])
    validation={'passed':passed,'transport':transport,'offloaded':offloaded,'restored':restored,
                'successful':sum(r['ok'] for r in records.values()),
                'evicted':evicted,'resumed':resumed,'output_parity':
                records['reference'].get('output_ids')==records['preempted'].get('output_ids')}
    (out/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    if not passed: raise RuntimeError('Forced QLM preemption/resume GPU validation failed')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--transport',choices=['recompute','cpu-kv'],default='recompute')
    args=p.parse_args();run(args.out,args.transport)
