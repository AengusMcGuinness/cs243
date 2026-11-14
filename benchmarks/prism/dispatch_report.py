"""Audit and plot the exploratory accepted-set variant without replacing Figure 5."""
import argparse
import json
from pathlib import Path

from benchmarks.prism.adapted_report import read_case, COLORS
from benchmarks.prism.metrics import parity


def build(primary, followup, output):
    primary,followup,output=map(Path,(primary,followup,output));output.mkdir(parents=True,exist_ok=True)
    names={'static':'l4-fig05-rate-static-001','muxserve-port':'l4-fig05-rate-muxserve-port-027',
           'qlm-port':'l4-fig05-rate-qlm-port-040','serverless-port':'l4-fig05-rate-serverless-port-053',
           'prism':'l4-fig05-rate-prism-014'}
    cases={mode:read_case(primary/name) for mode,name in names.items()}
    new=read_case(followup/'accepted-set-rate8-s5');original=read_case(followup/'accepted-set-original-slo')
    if any(c is None for c in [new,original,*cases.values()]):raise ValueError('All matched trials must be complete')
    controls=('capacity_bytes','slots','logical_slab_pages')
    spec=json.loads((new['path']/'controlled-spec.json').read_text())
    if spec.get('local_dispatch_policy')!='accepted_set':raise ValueError('Wrong dispatch variant')
    core=('native_memory.py','native_cancel.py','replay.py','runtime.py','instrumentation.py',
          'controlled.py','configure.py','metrics.py','native_preemption.py')
    comparisons=[]
    for mode,c in cases.items():
        other=json.loads((c['path']/'controlled-spec.json').read_text())
        if c['audit']['materialized_plan_sha256']!=new['audit']['materialized_plan_sha256'] or c['slos']!=new['slos']:
            raise ValueError('Workload or SLO mismatch')
        if c['case']['gpus']!=new['case']['gpus'] or any(spec[k]!=other[k] for k in controls):
            raise ValueError('Hardware/model/memory mismatch')
        a,b=c['audit']['harness_sha256'],new['audit']['harness_sha256']
        if any(a.get(k)!=b.get(k) or k not in a for k in core):raise ValueError('Shared runtime mismatch')
        comparisons.append({'baseline':mode,'case':c['path'].name,
            'shared_core_hashes_match':True,'output_parity':parity(c['requests'],new['requests']),
            'source_changes':{k:{'baseline':a[k],'accepted_set':b[k]} for k in sorted(a.keys()&b.keys()) if a[k]!=b[k]},
            'attainment_difference_percentage_points':{k:100*(new['summary'][k]-c['summary'][k])
                for k in ('ttft_attainment','tpot_attainment')}})
    result={'scope':'Exploratory follow-up selected after primary outcomes; original Figure 5 remains intact',
            'source_window_seconds':[150,270],'gpus':2,'replication':8,'slo_factors':{'ttft':5,'tpot':5},
            'materialized_plan_sha256':new['audit']['materialized_plan_sha256'],
            'reference_slo_check':original['summary'],
            'accepted_set_validation':json.loads((new['path']/'validation.json').read_text()),
            'results':{m:{'case':c['path'].name,'request_sha256':c['audit']['request_sha256'],'summary':c['summary']}
                       for m,c in {**cases,'accepted_set':new}.items()},
            'comparisons':comparisons,
            'limitations':['One repetition; execution order and source version changed',
                           'Concurrent BF16 output differences remain; no significance claim',
                           'Full accepted-set dispatch is closer to Algorithm 2, but backend-empty gating and late-work fallback remain adaptations',
                           'Not a replacement of the complete primary sweep or a full baseline reproduction']}
    (output/'l4-accepted-set-followup.json').write_text(json.dumps(result,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.hashsalt':'prism-dispatch-followup','font.size':9})
    modes=['qlm-port','serverless-port','static','muxserve-port','prism','accepted_set']
    labels=['QLM\nport','ServerlessLLM\nport','Static','MuxServe\nport','PRISM\none/model/tick','PRISM\naccepted set']
    colors=[COLORS.get(m,'#009e73') for m in modes]
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,metric in zip(axes,('ttft_attainment','tpot_attainment')):
        vals=[result['results'][m]['summary'][metric] for m in modes]
        ax.bar(range(len(modes)),vals,color=colors)
        ax.set_xticks(range(len(modes)),labels,fontsize=7);ax.set_ylim(0,1.12)
        ax.set_ylabel(metric.replace('_attainment','').upper()+' attainment / all offered requests')
        for i,v in enumerate(vals):ax.text(i,v+.02,f'{100*v:.1f}%',ha='center',fontsize=8)
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('Exploratory Algorithm 2 dispatch check — identical 8× workload and SLOs')
    fig.text(.5,.015,'Single runs • source/order confounding • BF16 output parity audited separately • primary curves retained',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.06,1,.94))
    stem=output/'l4-accepted-set-followup'
    for extension in ('png','pdf','svg'):
        metadata={'CreationDate':None,'ModDate':None} if extension=='pdf' else {'Date':None} if extension=='svg' else {}
        fig.savefig(stem.with_suffix('.'+extension),dpi=170,bbox_inches='tight',metadata=metadata)
        if extension=='svg':
            path=stem.with_suffix('.svg');path.write_text('\n'.join(l.rstrip() for l in path.read_text().splitlines())+'\n')
    plt.close(fig)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('primary');p.add_argument('followup')
    p.add_argument('--out',default='report/prism_figures');args=p.parse_args()
    r=build(args.primary,args.followup,args.out)
    print(json.dumps({'accepted_set_validation':r['accepted_set_validation'],
                      'comparisons':[{'baseline':c['baseline'],**c['attainment_difference_percentage_points']} for c in r['comparisons']]}))


if __name__=='__main__':main()
