#!/usr/bin/env python3
"""Generate report tables only after all measured validity gates pass."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'benchmarks/results/l4_profile/campaign01'


def main():
    data = json.loads((DATA/'MEASURED_SUMMARY.json').read_text())
    evaluation = json.loads((DATA/'evaluation.json').read_text())
    actual = json.loads((DATA/'actual-validation.json').read_text())
    assert data['complete'] and evaluation['performance_claim_ready']
    assert actual['valid'] == actual['planned'] == 18
    groups = {(g['condition'], g['mode']): g['metrics'] for g in data['groups']}
    burst = {mode: groups['burst', mode] for mode in ['baseline', 'independent', 'joint']}
    count = sum(p['requested'] for r in data['runs'] for p in r['phases'].values())
    failed = sum(p['failed'] for r in data['runs'] for p in r['phases'].values())
    assert failed == 0
    maximum_gpu = max(r['peak_gpu_mib'] for r in data['runs'])
    maximum_pss = max(r['peak_process_tree_pss_mib'] for r in data['runs'])/1024
    text = r'''\section{Repeated, calibrated two-model comparison}
We ran three randomized trials of static vLLM, the independent adapter, and
joint control: 18 fresh burst/idle cases, with mode order selected by seed 243.
Each case serves 32 moderate requests per model, warms six 8K Qwen prefixes,
and repeats those six prefixes after either a Llama burst (16 requests, 8K
inputs, concurrency 4) or a fresh matched idle gap. The idle gap equals that
mode/trial's measured burst duration. Both adapters use the same calibrated
8K costs, retention floors, 6\,GiB Store cap, and 4\,GiB hard shared GPU KV cap.
Static vLLM receives 2\,GiB per model. Physical layouts, token block sizes,
dtypes, group specifications, payload sizes and source hashes are inspected
on the actual workers. Each mode's warmed set fits the static share.

'''
    text += f'All {count:,} requests completed. Full output sets matched their paired baseline\n'
    text += r'''references, and warm/return sets matched exactly. All 18 cases pass measured
geometry/budget checks; every adapter burst physically reclaims Qwen pages;
every idle return has complete expected GPU prefix hits and zero Store restores.
The native lease audit records at most 4\,GiB of mapped KV at every growth
boundary, rather than inferring matching capacity from command-line settings.
'''
    text += f'Peak sampled whole-GPU memory is {maximum_gpu:,}\\,MiB; maximum process-tree\nPSS is {maximum_pss:.2f}\\,GiB on the 32\\,GiB host. Startup memory peaks are not sampled.\n\n'
    text += r'''\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{hybrid_policy_trials.pdf}
\caption{All three trials (points) and their medians (bars), with a 1\,s TTFT
SLO fixed before the campaign. Return p95 is computed from each six-request
return set, then summarized across trials; it is not a pooled percentile.
Three trials do not establish statistical equivalence or production behavior.}
\end{figure}

\begin{table}[htbp]
\centering\small\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrrr}
\toprule
System & Llama burst (s) & Return p95 (ms) & Return SLO hits & SLO-good/\$ \\
\midrule
'''
    for mode, label in [('baseline', 'Static baseline'), ('independent', 'Independent'), ('joint', 'Joint')]:
        g = burst[mode]
        text += (f"{label} & {g['burst_request_window_s']['median']:.2f} & "
                 f"{g['return_p95_ttft_ms']['median']:,.1f} & "
                 f"{g['return_slo_good_requests']['median']:g}/6 & "
                 f"{g['slo_good_requests_per_workload_dollar']['median']:,.0f}" + r' \\' + '\n')
    text += r'''\bottomrule
\end{tabular}
\caption{Three-trial medians for burst cases. The last column counts all requests
meeting the 1\,s TTFT SLO in the workload window, and uses the sampled window's
host/EBS/IPv4 cost estimate. It excludes server startup, cleanup, S3, and other
instance setup time. Full-run costs and both normalizations are retained in
\texttt{MEASURED\_SUMMARY.json}; these are experiment estimates, not an invoice.}
\end{table}

\paragraph{What changed.}
'''
    written = burst['independent']['llama_bytes_demoted_during_gap']['median']/1e9
    text += f'The independent policy acknowledges {written:.2f}\\,GB of Llama demotions\n'
    text += r'''during the burst, despite those prefixes having poor measured save/restore
value. Joint control drops those Llama pages instead (zero Llama demotion bytes
in all three trials), eliminating much of that overhead. Its burst time is close
to the static baseline's in this trace, but Qwen's return is still much slower.
The isolated restore speedup therefore does not establish a full-workload win.

\paragraph{Why Qwen still loses.}
The joint policy uses a fixed recency proxy, $p=\exp[-\mathrm{age}/(60\,\mathrm{s})]$,
not a learned probability for this known return trace. With the measured Qwen
costs, it stops retaining pages after approximately 9.1\,s of age. It drops the
Qwen pages reclaimed during these bursts; only about 40\,MB of earlier moderate
prefixes remains in the Store immediately after the burst. Restores counted
later in the return phase can include newly demoted data during that phase,
so GET counts alone do not prove that the warm set survived the burst.

The independent policy has a different admission problem. Llama fills the Store
with low-value data; its existing-data retention floors do not reserve empty
capacity for Qwen's later demotion. The planner counts immediately free Store
bytes, without crediting safely evictable over-floor data, and drops some Qwen
pages before the lower-level admission path can reclaim that space. It retains
'''
    retained = burst['independent']['qwen_store_ready_bytes_after_gap']['median']/1e9
    text += f'only {retained:.2f}\\,GB of Qwen data immediately after the burst.\n'
    text += r'''This limits reusable contiguous prefixes. Both policies preserve outputs,
but neither beats the static baseline's protected GPU hits or its measured
SLO-good requests per dollar in this workload.

\paragraph{Cost basis.}
The common estimate is \$0.790734 per host-hour: the observed g6.2xlarge Spot
price (\$0.7682/h), 160\,GiB gp3 storage at the current Price List API rate,
and one public IPv4 address. The public IPv4 rate is documented at
\url{https://aws.amazon.com/vpc/pricing/}. API responses, calculation assumptions,
case wall times and resource traces are retained with the results. Per-case
archives were uploaded between runs, and the final validated archive triggers
instance shutdown. The EC2 host terminates on OS shutdown and deletes its root
volume; an independent inactivity watchdog and absolute deadline protect an
interrupted controller.
'''
    (ROOT/'report/hybrid_campaign_results.tex').write_text(text)
    print(f'Generated report section from {count} successful requests in all18 valid cases.')


if __name__ == '__main__':
    main()
