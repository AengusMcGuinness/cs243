"""Follow-up diagnostics after the predeclared primary matrix; never replace it.

The initial 16 req/s arbitration workload queues for tens of seconds on the L4.
Repeat its exact SLO/length/model sweep at 2 req/s, a fixed eightfold rate reduction.
Separately test whether MPS changes the two-process native allocator comparison.
These hypotheses were selected after inspecting primary results, not preregistered
paper reproductions. No outcome is assumed and all results/failures are retained.
"""
import argparse
import datetime
import json
import random
from pathlib import Path

from benchmarks.prism.figure_campaign import run_two
from benchmarks.prism.runtime import prepare_runtime
from benchmarks.prism.workload import ROOT


def matrix():
    mps=[dict(name=f'mps-fig14-{mode}-rate8',figure=14,panel='constant',
              mode=mode,request_rate=8,duration=60,two_model=True,use_mps=True,
              supplemental=True,purpose='MPS process concurrency sensitivity')
         for mode in ('static','elastic')]
    arbitration=[dict(name=f'lowrate-fig08-{mode}-s{scale}',figure=8,panel='arbitration',
                      mode=mode,request_rate=2,duration=32,slo_scale=scale,two_model=True,
                      supplemental=True,purpose='Eightfold lower offered rate with unchanged SLO factors')
                 for mode in ('elastic','local') for scale in (1,2,3,4,5)]
    random.Random(243).shuffle(arbitration)
    return mps+arbitration


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--two-profile',default='results/two-prefill/prefill-profile.json')
    p.add_argument('--latest-start-utc',required=True,help='ISO UTC timestamp; never start another case after this')
    args=p.parse_args();deadline=datetime.datetime.fromisoformat(args.latest_start_utc)
    if deadline.tzinfo is None:raise ValueError('Timezone required')
    args.out.mkdir(parents=True,exist_ok=True)
    protocol={'cases':matrix(),'selected_after_initial_results':True,
              'primary_results_retained':True,'slo_recalibrated':False,
              'latest_start_utc':args.latest_start_utc,
              'limitation':'Exploratory single-run diagnostics; MPS comparisons use the earlier matched MPS-off cases, with time/order confounding',
              'rate_basis':'Initial 16 req/s two-3B run had tens of seconds of queueing; fixed eightfold reduction tests the same policy outside that overloaded regime'}
    (args.out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    prepare_runtime(ROOT/'prism',controlled=True)
    # The primary idle sweep observed no idle evictions. Validate that path with
    # explicit memory pressure, while retaining the inactive primary results.
    if datetime.datetime.now(datetime.timezone.utc)<deadline:
        probe=args.out.parent/'idle-eviction-probe'
        if not (probe/'validation.json').exists():
            from benchmarks.prism.idle_probe import run as idle_probe
            idle_probe(probe,'results/controlled-preflight/prefill-profile.json')
        if not json.loads((probe/'validation.json').read_text())['passed']:
            raise RuntimeError('Idle-eviction probe did not validate the pressure path')
    for case in protocol['cases']:
        now=datetime.datetime.now(datetime.timezone.utc)
        if now>=deadline:
            (args.out/'stopped-at-deadline.json').write_text(json.dumps({'utc':now.isoformat(),'next_case':case['name']})+'\n')
            return
        out=args.out/case['name']
        if (out/'summary.json').exists():continue
        try:
            run_two(case,out,args.two_profile,use_mps=case.get('use_mps',False))
            status={'case':case['name'],'status':'complete'}
        except Exception as exc:
            status={'case':case['name'],'status':'invalid','error':str(exc)}
        with (args.out/'status.jsonl').open('a') as sink:sink.write(json.dumps(status)+'\n')


if __name__=='__main__':main()
