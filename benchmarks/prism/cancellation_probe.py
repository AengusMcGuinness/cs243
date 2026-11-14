"""Force a live client timeout, then verify the same QLM queue serves new work."""
import argparse
import asyncio
import json
import time
from pathlib import Path
from benchmarks.prism.baseline_campaign import environment
from benchmarks.prism.configure import command
from benchmarks.prism.controlled import configuration
from benchmarks.prism.replay import materialize,request
from benchmarks.prism.runtime import prepare_runtime,server
from benchmarks.prism.slos import reference_slos
from benchmarks.prism.workload import ROOT


def run(out,profile):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    prepare_runtime(ROOT/'prism',controlled=True)
    configs,plan=configuration(gpus=1,mode='prism',max_engines_per_gpu=8)
    configs=[c for c in configs if c['model_name']=='model_1']
    configs[0]['init_placements']=[{'gpu_ids':[0],'on':True,'max_memory_pool_size':16}]
    path=out/'models.json';path.write_text(json.dumps(configs,indent=2)+'\n')
    slos=reference_slos(8);env=environment(out,plan,slos,'qlm-port',profile)
    tokens=materialize([{'id':'cancel-running','model':'model_1','prompt':'Hello ',
        'input_tokens':128,'output_tokens':1024,'offset_s':0},
        {'id':'after-cancel','model':'model_1','prompt':'Hello ',
         'input_tokens':128,'output_tokens':16,'offset_s':0}],configs)
    async def exercise():
        import aiohttp
        async with aiohttp.ClientSession() as session:
            first=await request(session,'http://127.0.0.1:30000',tokens[0],time.monotonic(),slos,1,10)
            await asyncio.sleep(4)
            second=await request(session,'http://127.0.0.1:30000',tokens[1],time.monotonic(),slos,1,30)
            await asyncio.sleep(6)  # Let the next controller tick expose stale groups.
            return [first,second]
    with server(command(path.resolve(),1,'prism',workers_per_gpu=1),out,env=env):
        rows=asyncio.run(exercise())
    (out/'requests.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    events=[json.loads(l) for l in (out/'events.jsonl').read_text().splitlines()]
    cancels=[e for e in events if e['kind']=='benchmark_cancelled' and e['rid']=='cancel-running']
    # An actual decode must have occurred before timeout; a never-started request
    # would not test retirement of a running controller group.
    # paper_tokens emits per-batch deltas, normally 1; sum them before cancellation.
    before=sum(e.get('decode_tokens',0) for e in events if e['kind']=='paper_tokens' and
               cancels and e['wall_s']<cancels[0]['wall_s'])
    decisions=[e for e in events if e['kind']=='baseline_decision']
    passed=(not rows[0]['ok'] and rows[1]['ok'] and rows[1]['output_tokens']==16
            and len(cancels)==1 and cancels[0]['controller_notified'] and before>16
            and decisions and decisions[-1]['heads']=={})
    result={'passed':bool(passed),'first_timed_out':not rows[0]['ok'],
            'followup_succeeded':rows[1]['ok'],'tokens_before_cancel':before,
            'cancel_events':cancels,'final_controller_decision':decisions[-1] if decisions else None,
            'requests':len(rows),'expected_successes':1,'scope':'Forced timeout and subsequent admission on one active Qwen1.5B queue'}
    (out/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    if not passed:raise RuntimeError('Cancellation GPU validation failed')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--profile',type=Path,default=Path('results/baseline-batched/profile.json'))
    a=p.parse_args();run(a.out,a.profile)


if __name__=='__main__':main()
