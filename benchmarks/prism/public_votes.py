"""Figures 12/13 layout diagnostics using public Arena vote timestamps.

A filtered vote record is not a request arrival, and absent votes are not proof
that a service was idle. These plots must never be relabelled as PRISM traces.
"""
import argparse
import datetime
import gzip
import hashlib
import json
from pathlib import Path
from benchmarks.prism.trace_figures import Trace,analyze,save_figure


def run(source,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    source=Path(source);out=Path(output);out.mkdir(parents=True,exist_ok=True)
    with gzip.open(source,'rt') as f:rows=[json.loads(line) for line in f]
    parsed=[];naive=0
    for row in rows:
        instant=datetime.datetime.fromisoformat(row['timestamp'])
        if instant.tzinfo is None:
            naive+=1;instant=instant.replace(tzinfo=datetime.timezone.utc)
        parsed.append((instant.timestamp(),row['model_a'],row['model_b']))
    start=min(t for t,a,b in parsed);end=max(t for t,a,b in parsed)
    events=[{'timestamp_s':t-start,'model':model} for t,a,b in parsed for model in (a,b)]
    trace=Trace('Public Arena votes (2025; timestamp proxy)',events,end-start,
                hashlib.sha256(source.read_bytes()).hexdigest(),False,start)
    result=analyze(trace)
    result['active_sets'].pop('event_times_s')
    result.update(votes=len(rows),model_vote_events=len(events),timestamps_without_timezone=naive,
                  observation_start=datetime.datetime.fromtimestamp(start,datetime.timezone.utc).isoformat(),
                  observation_end=datetime.datetime.fromtimestamp(end,datetime.timezone.utc).isoformat())
    result['limitations']+=['Filtered vote timestamps, not request-arrival timestamps or complete serving exposure',
        'Each vote supplies two model-presence events; repeated votes are retained',
        'Naive timestamps are treated as UTC solely for day alignment; source timezone is unverified',
        'This dataset revision is not established as any PRISM evaluation trace']
    (out/'public-arena-vote-audit.json').write_text(json.dumps(result,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    values=[result['active_sets']['full_hour_counts'],[r['pearson'] for r in result['consecutive_day_correlations']]]
    for ax,v,ylabel in zip(axes,values,('Model-set switches / observed hour','Consecutive-day minute-count correlation')):
        if v:ax.boxplot([v],tick_labels=['Public votes'],showfliers=False)
        ax.set(ylabel=ylabel);ax.grid(alpha=.2)
    fig.suptitle('Figure 12 layout — public Arena vote-time proxy, not the PRISM request traces')
    fig.text(.5,.01,'120-second active window; complete UTC-assumed days only; filtered votes do not establish service activity',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,.95));save_figure(fig,out,'figure12-public-vote-proxy')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    values=[[r['per_hour'] for r in result['idle_intervals'].values()],list(result['minute_rate_cv'].values())]
    for ax,v,ylabel in zip(axes,values,('Inter-vote gaps >10s / observed hour','CV of per-minute model-vote counts')):
        v=sorted(v);ax.plot(np.linspace(0,1,len(v)),v);ax.set(xlabel='Model fraction',ylabel=ylabel);ax.grid(alpha=.2)
    fig.suptitle('Figure 13 layout — public vote-time proxy; gaps are not verified model idle periods')
    fig.tight_layout();save_figure(fig,out,'figure13-public-vote-proxy')
    return {'votes':len(rows),'models':result['models'],'complete_days':result['complete_days'],
            'correlation_pairs':len(result['consecutive_day_correlations'])}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();print(json.dumps(run(a.source,a.out)))
