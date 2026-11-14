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
        if mode=='qlm-port':
            from benchmarks.prism.adapted_report import read_case
            audited=read_case(target)
            timing_errors=[r for r in audited['requests'] if not r['ok'] and 'timing' in r.get('error','')]
            final_resumes=[e for e in audited['events']
                           if e['kind']=='baseline_prefill_completion_timed' and e['restored']]
            record={'passed':not timing_errors,'successful_timelines_verified':audited['summary']['successful'],
                    'timing_errors':timing_errors,'resumed_final_tokens_observed':len(final_resumes),
                    'resumed_final_token_events':final_resumes}
            (target/'timing-validation.json').write_text(json.dumps(record,indent=2)+'\n')
            if timing_errors:
                raise RuntimeError('QLM timing regression remains; stop before end-to-end comparisons')


if __name__=='__main__':
    import argparse
    from benchmarks.prism.runtime import prepare_runtime
    from benchmarks.prism.workload import ROOT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--profile',type=Path,required=True)
    args=parser.parse_args();prepare_runtime(ROOT/'prism',controlled=True)
    run_full(args.out,args.profile)

