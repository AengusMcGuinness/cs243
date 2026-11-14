"""Repeat original-SLO time-sharing baselines without Prism's five-second delay."""
import json
from pathlib import Path

from benchmarks.prism.baseline_campaign import run_case


def run_full(output,profile):
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    protocol={'controller_interval_s':1,'duration_s':600,'slo_scale':1,
        'methods':['serverless-port','qlm-port'],
        'reason':'Remove the inherited five-second Prism global placement delay from time-sharing baseline dispatch',
        'basis':{'serverless':'Pinned StorageAwareScheduler._control_loop awaits asyncio.sleep(1)',
                 'qlm':'Pinned Queue.run_queue continuously reorders and dispatches; one second is an explicit bounded MILP adaptation'},
        'earlier_runs':'Retained under baseline-full with their original five-second driver; not overwritten',
        'no_slo_recalibration':True}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    for mode in protocol['methods']:
        target=out/(mode+'-s1-interval1')
        if (target/'summary.json').exists():
            continue
        run_case(mode,target,profile,600,preempt=mode=='qlm-port',controller_interval_s=1)

