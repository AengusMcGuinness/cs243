"""Separate native-batch-limit follow-up; never replace the primary sweep."""
import argparse
import json
from pathlib import Path

from benchmarks.prism.adapted_report import read_case
from benchmarks.prism.campaign import Case, run_case
from benchmarks.prism.runtime import prepare_runtime
from benchmarks.prism.slos import reference_slos
from benchmarks.prism.workload import ROOT, freeze


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    descriptions=[{'name':'native-limit-prism-original-slo','mode':'prism','replication':1,'slo_scale':1},
                  {'name':'native-limit-static-rate16-s5','mode':'static','replication':16,'slo_scale':5},
                  {'name':'native-limit-prism-rate16-s5','mode':'prism','replication':16,'slo_scale':5}]
    protocol={'selected_after_primary_outcomes':True,'primary_results_replaced':False,
              'basis':'Pinned tp_worker.update_memory_info derives max_running_requests from native token capacity when unspecified; primary adapter explicitly imposed 128',
              'observation':'At 32x load, model_1 median running batch reached 128 while sampled physical memory stayed below device capacity; this does not prove the bottleneck',
              'max_running_requests':None,'max_inflight':8192,'timeout_s':120,
              'local_dispatch_policy':'accepted_set','original_slos_first':True,
              'source_window_seconds':[150,270],'cases':descriptions,
              'limitations':['Exploratory single runs, not the five-method primary grid',
                             'Client limit exceeds every offered request in these replays; intended-arrival timeout remains',
                             'Both client and backend limits change; their individual causal effects are not isolated',
                             'No matching H100 measurement or general PRISM advantage is assumed']}
    (args.out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    prepare_runtime(ROOT/'prism',controlled=True)
    for description in descriptions:
        out=args.out/description['name']
        if not (out/'summary.json').exists():
            case=Case(models=8,gpus=2,model_profile='controlled-pressure',migration_threshold=.01,
                      duration_s=120,trace_start_s=150,local_dispatch_policy='accepted_set',
                      max_running_requests=None,max_inflight=8192,**description)
            rows,meta=freeze(ROOT/'prism/benchmark/multi-model/real_trace.pkl',start=150,duration=120,
                             replication=case.replication)
            run_case(case,rows,meta,reference_slos(8),out,120,'results/controlled-preflight/prefill-profile.json')
        data=read_case(out)
        cmd=json.loads((out/'server-command.json').read_text())
        if '--max-running-requests' in cmd:raise ValueError('Native default was overridden')
        if data['audit']['failures'].get('client_overload'):raise ValueError('Client cap still bound this follow-up')
        print(json.dumps({'case':out.name,'native_timing_audit_passed':True,'summary':data['summary']}),flush=True)


if __name__=='__main__':main()
