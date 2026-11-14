"""Plot audited fixed-SLO observations without claiming output-parity validation."""
import argparse
import json
from pathlib import Path


def plot(audit_path,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    audit=json.loads(Path(audit_path).read_text());cases=audit['cases']
    order=('static','elastic','local','prism')
    cases=sorted(cases,key=lambda c:order.index(c['mode']))
    if len(cases)!=4 or {c['mode'] for c in cases}!=set(order):raise ValueError('Expected four matched ablations')
    if any(c['summary']['slo_provenance'].get('l4_recalibrated') is not False for c in cases):raise ValueError('Fixed targets required')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    colors=['#9467bd','#e69f00','#009e73','#1675be']
    for ax,metric in zip(axes,('ttft','tpot')):
        values=[100*c['summary'][metric+'_attainment'] for c in cases]
        bars=ax.bar([c['mode'] for c in cases],values,color=colors)
        ax.bar_label(bars,labels=[f'{v:.1f}%' for v in values],padding=3)
        ax.set(ylabel='Offered requests meeting SLO (%)',ylim=(0,100),title=metric.upper());ax.grid(axis='y',alpha=.2)
    fig.suptitle('Controlled smaller-model regime — original absolute reference SLOs')
    fig.text(.5,.01,'678 requests per method • two active L4s • single runs • Prism migration threshold 0 • parity audit retained',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.05,1,.94));output=Path(output)
    for ext in ('png','pdf','svg'):fig.savefig(output.with_suffix('.'+ext),dpi=170,bbox_inches='tight')
    plt.close(fig)
    output.with_suffix('.json').write_text(json.dumps({'scope':'Raw diagnostic, not a full paper reproduction',
        'source_audit':str(Path(audit_path).resolve()),'output_parity':audit['output_parity'],
        'limitations':audit['limitations'],'cases':cases},indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('audit',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();plot(a.audit,a.out)
