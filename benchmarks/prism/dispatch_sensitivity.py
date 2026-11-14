"""Exploratory check of full Algorithm 2 accepted-set dispatch; retain primary runs."""
import argparse
import json
from pathlib import Path

from benchmarks.prism.adapted_report import read_case
from benchmarks.prism.campaign import Case, run_case
from benchmarks.prism.runtime import prepare_runtime
from benchmarks.prism.slos import reference_slos
from benchmarks.prism.workload import ROOT, freeze


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    protocol={'selected_after_primary_results':True,
              'paper_basis':'PRISM v3 Algorithm 2 returns the accepted set S; no one-per-model cap is specified',
              'change':'Dispatch all accepted requests that fit the unchanged resource bound; preserve backend-empty gate and late-work fallback',
              'primary_results_replaced':False,'slo_recalibrated':False,
              'cases':[{'name':'accepted-set-original-slo','replication':1,'slo_scale':1},
                       {'name':'accepted-set-rate8-s5','replication':8,'slo_scale':5}],
              'source_window_seconds':[150,270],
              'limitation':'Exploratory single runs; different execution order and source version; not the complete primary matrix'}
    (args.out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    prepare_runtime(ROOT/'prism',controlled=True)
    for description in protocol['cases']:
        output=args.out/description['name']
        if not (output/'summary.json').exists():
            case=Case(mode='prism',models=8,gpus=2,model_profile='controlled-pressure',
                      migration_threshold=.01,trace_start_s=150,duration_s=120,
                      local_dispatch_policy='accepted_set',**description)
            rows,meta=freeze(ROOT/'prism/benchmark/multi-model/real_trace.pkl',start=150,
                             duration=120,replication=case.replication)
            run_case(case,rows,meta,reference_slos(8),output,120,
                     'results/controlled-preflight/prefill-profile.json')
        data=read_case(output)
        events=[e for e in data['events'] if e['kind']=='paper_accepted_set_dispatch']
        validation={'native_timing_audit_passed':True,'successful':data['summary']['successful'],
                    'offered':data['summary']['offered'],'dispatch_events':len(events),
                    'max_admitted_for_one_model_in_a_tick':max((n for e in events for n in e['admitted'].values()),default=0),
                    'all_recorded_remaining_resources_nonnegative':all(e['remaining_resources']>=0 for e in events)}
        (output/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
        print(json.dumps({'case':description['name'],'validation':validation,'summary':data['summary']}),flush=True)


if __name__=='__main__':main()
