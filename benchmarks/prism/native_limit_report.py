"""Report the exploratory native concurrency-limit pair separately."""
import argparse
import json
from pathlib import Path

from benchmarks.prism.adapted_report import read_case, COLORS
from benchmarks.prism.metrics import parity


def build(root, output):
    root,output=Path(root),Path(output);output.mkdir(parents=True,exist_ok=True)
    names={'original_slo':'native-limit-prism-original-slo',
           'static':'native-limit-static-rate16-s5','prism':'native-limit-prism-rate16-s5'}
    cases={key:read_case(root/name) for key,name in names.items() if (root/name/'summary.json').exists()}
    report={'scope':'Exploratory native concurrency-limit follow-up, separate from primary Figure 5',
            'completed_cases':list(cases),'missing_cases':[v for k,v in names.items() if k not in cases],
            'results':{},'limitations':['Single trials selected after primary outcomes',
              'Both backend and client limits changed; their individual effects are not isolated',
              'Full accepted-set PRISM retains backend-empty gating and late-work fallback',
              'The 120-second intended-arrival timeout remains; H100 KVPR/concurrency equivalence is unverified']}
    for key,c in cases.items():
        command=json.loads((c['path']/'server-command.json').read_text())
        if '--max-running-requests' in command or c['case'].get('max_running_requests') is not None:
            raise ValueError('Expected native backend limit')
        if c['case']['max_inflight']<c['summary']['offered'] or c['audit']['failures'].get('client_overload'):
            raise ValueError('Client limit can constrain this follow-up')
        resources=c['audit']['resources']['windows']['offering']
        maximum=max(v['running']['max'] for v in resources['per_model_engine_samples'].values())
        report['results'][key]={'case':c['path'].name,'summary':c['summary'],'resources':resources,
              'max_per_model_running_batch':maximum,'request_sha256':c['audit']['request_sha256'],
              'materialized_plan_sha256':c['audit']['materialized_plan_sha256'],
              'observed_kvpr':c['audit'].get('observed_kvpr')}
    complete=not report['missing_cases']
    if complete:
        a,b=cases['static'],cases['prism']
        if a['audit']['materialized_plan_sha256']!=b['audit']['materialized_plan_sha256'] or a['slos']!=b['slos']:
            raise ValueError('Unmatched workload/SLO pair')
        if a['audit']['harness_sha256']!=b['audit']['harness_sha256']:
            raise ValueError('Follow-up source versions differ')
        report['output_parity']=parity(a['requests'],b['requests'])
        report['matched_request_plan_slos_and_source']=True
        report['prism_relative_change_percent']={
            metric:100*(b['summary'][metric]/a['summary'][metric]-1)
            for metric in ('mean_ttft_s','mean_tpot_s','wall_tokens_per_s')}
    report['complete']=complete
    (output/'l4-native-limit-followup.json').write_text(json.dumps(report,indent=2)+'\n')
    if not complete:return report
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.hashsalt':'prism-native-limit-followup','font.size':9})
    fig,axes=plt.subplots(1,3,figsize=(12,3.7));modes=('static','prism')
    for i,mode in enumerate(modes):
        r=report['results'][mode];s=r['summary']
        axes[0].bar([i*.36,1+i*.36],[s['ttft_attainment'],s['tpot_attainment']],width=.32,
                    color=COLORS[mode],label=mode)
        axes[1].bar(i,s['successful']/s['offered'],color=COLORS[mode])
        axes[1].text(i,s['successful']/s['offered']+.02,f"{s['successful']}/{s['offered']}",ha='center',fontsize=8)
        axes[2].bar(i,r['max_per_model_running_batch'],color=COLORS[mode])
    axes[0].set_xticks([.18,1.18],['TTFT','TPOT']);axes[0].set_ylabel('Attainment / all offered requests');axes[0].legend()
    axes[1].set_ylabel('Successful / offered requests');axes[2].set_ylabel('Largest sampled per-model running batch')
    for ax in axes[:2]:ax.set_ylim(0,1.12)
    for ax in axes[1:]:ax.set_xticks([0,1],['Static','PRISM'])
    axes[2].axhline(128,color='gray',ls=':',label='Primary adapter cap');axes[2].legend(fontsize=8)
    for ax in axes:ax.grid(axis='y',alpha=.2)
    fig.suptitle('Exploratory native concurrency limits — 16× load; reference SLO factor 5')
    parity_label='passed' if report['output_parity']['passed'] else 'failed'
    tpot_change=report['prism_relative_change_percent']['mean_tpot_s']
    fig.text(.5,.01,f'Single trials • exact output parity {parity_label} • PRISM mean TPOT change: {tpot_change:+.1f}% • primary curves retained',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.06,1,.94))
    for extension in ('png','pdf','svg'):
        metadata={'CreationDate':None,'ModDate':None} if extension=='pdf' else {'Date':None} if extension=='svg' else {}
        path=output/('l4-native-limit-followup.'+extension)
        fig.savefig(path,dpi=170,bbox_inches='tight',metadata=metadata)
        if extension=='svg':path.write_text('\n'.join(l.rstrip() for l in path.read_text().splitlines())+'\n')
    plt.close(fig)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root');p.add_argument('--out',required=True)
    args=p.parse_args();r=build(args.root,args.out)
    print(json.dumps({'complete':r['complete'],'completed_cases':r['completed_cases'],'missing_cases':r['missing_cases']}))


if __name__=='__main__':main()
