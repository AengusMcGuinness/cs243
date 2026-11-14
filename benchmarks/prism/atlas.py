"""Build a portable PDF atlas from measured plots and explicit coverage gaps."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def tex(value):
    replacements={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$',
                  '#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}',
                  '^':r'\textasciicircum{}','–':'--','—':'---','×':r'\ensuremath{\times}',
                  'τ':r'\ensuremath{\tau}','α':r'\ensuremath{\alpha}','≤':r'\ensuremath{\leq}'}
    return ''.join(replacements.get(c,c) for c in str(value))


def build(figures,output):
    figures=Path(figures).resolve();output=Path(output).resolve()
    coverage=json.loads((figures/'coverage.json').read_text())
    audit_path=figures/'l4-diagnostic-audit.json'
    audit=json.loads(audit_path.read_text()) if audit_path.exists() else {}
    sweeps=audit.get('sweep_coverage',{})
    completed=sum(v['measured'] for v in sweeps.values())
    supported=sum(v.get('supported_plot_points',v['measured']) for v in sweeps.values())
    planned=sum(v['planned'] for v in sweeps.values())
    campaign_path=figures/'campaign.json'
    campaign=json.loads(campaign_path.read_text()) if campaign_path.exists() else {}
    branch=campaign.get('branch','prism-benchmarks')
    profile_note=campaign.get('profile_note',
        'The requested two 3B and six 1B BF16 profile and a separate smaller controlled profile have completed '
        'full ten-minute comparisons. These runs do not establish a general Prism advantage or matching observed KV pressure.')
    page=[r'\documentclass[10pt]{article}',r'\usepackage[a4paper,margin=0.65in]{geometry}',
          r'\usepackage[T1]{fontenc}',r'\usepackage{lmodern,graphicx,booktabs,hyperref,xcolor}',
          r'\hypersetup{colorlinks=true,urlcolor=blue,linkcolor=blue}',
          r'\setlength{\parindent}{0pt}',r'\setlength{\parskip}{5pt}',r'\begin{document}',
          r'\begin{center}\LARGE PRISM on four L4 GPUs\\[6pt]\large Measurement atlas\end{center}',
          tex(f'Primary sweep coverage: {supported}/{planned} plotted settings from {completed} measured trials. '
              f'{supported-completed} repeated panel points share a trial, explicitly recorded in the audit.'),
          r'\textbf{This is a scaled implementation study, not a full reproduction of the paper.}',
          'One EC2 host provides four NVIDIA L4 GPUs (23,034 MiB each). Individual experiments use one, two, or four GPUs.',
          'Original absolute SLOs from the pinned public artifact were measured first. They remain unchanged. '
          'Later experiments use declared SLO factors; no L4 calibration was substituted. The artifact TTFT range '
          '(21.9--48.6 ms) differs from the paper v3 reported range (40--130 ms); its complete per-model table is unavailable.',
          tex(profile_note),
          'The controlled profile has three Qwen2.5-1.5B, one Qwen2.5-0.5B, and four SmolLM2-135M instances, '
          'with real GPU ballast and a 16 GiB weights-plus-KV budget per GPU. Conditional rate/memory scaling '
          'does not establish equivalent concurrency or compute-versus-memory bottlenecks.',
          'The named baselines are explicit ports on a common SGLang backend. They retain documented differences '
          'from the originals, including the unavailable MuxServe++ implementation. Private production traces and '
          'revenue records are unavailable. All performance measurements are from live inference.',
          'Every offered request remains in the SLO denominator. Latency averages include successful requests only; '
          'completion coverage is therefore reported alongside overloaded cases. Concurrent BF16 output parity '
          'is audited separately, and single trials do not provide run-to-run uncertainty estimates.',
          r'\textbf{Sources and evidence.} '
          r'\href{https://arxiv.org/abs/2505.04021v3}{PRISM paper v3}; '
          r'\href{https://github.com/Multi-LLM/prism-research/tree/595ec1f170e75a43897a7a2ad58ac5a9820aa2e8}{pinned public runtime}; '
          r'\href{https://github.com/AengusMcGuinness/cs243/tree/'+branch+r'}{implementation and audits}.',
          'Rebuild this atlas with the repository module '+r'\texttt{benchmarks.prism.atlas}. '
          'The neighboring HTML gallery provides the individual SVG/PDF/PNG plots and machine-readable audits.',
          r'\vfill\small Audit SHA-256: '+tex(hashlib.sha256(audit_path.read_bytes()).hexdigest() if audit_path.exists() else 'none')]
    assets=[]
    for item in coverage['figures']:
        number=item['id'];status=item['status'].replace('_',' ')
        page.extend([r'\clearpage',r'\section*{'+tex(f"Figure {number}: {item['title']}")+'}',
                     r'\textbf{Coverage:} '+tex(status)+'.'])
        if str(number) in sweeps:
            v=sweeps[str(number)];page.append(tex(f"{v['measured']} measured L4 trials support "
                f"{v.get('supported_plot_points',v['measured'])}/{v['planned']} planned plotted settings. "
                f"{v.get('shared_plot_points',0)} points reuse identical settings, not independent repetitions."))
        notes=item.get('notes',[])+item.get('unmet',[])
        if notes:page.append(tex(' '.join(notes)))
        image=figures/item['output'] if item.get('output') else None
        pdf=image.with_suffix('.pdf') if image else None
        if pdf is not None and pdf.exists():
            page.extend([r'\begin{center}',r'\includegraphics[width=\linewidth,height=0.67\textheight,keepaspectratio]{\detokenize{'+str(pdf)+'}}',r'\end{center}'])
            assets.append({'figure':number,'file':pdf.name,'sha256':hashlib.sha256(pdf.read_bytes()).hexdigest()})
        else:
            page.extend([r'\vspace{1cm}\begin{center}\Large Not reproduced\end{center}',
                         'No measured curve is substituted for this missing experiment.'])
            for required in item.get('inputs',[]):page.append(r'\textbullet\ '+tex(required)+r'\par')
        page.append(r'\vfill\small '+tex('See the figure gallery and its referenced audit for source windows, model mapping, baseline differences, and validation limits.'))
        companion=figures/f'l4-figure{number:02d}-coverage-diagnostic.pdf'
        if number in (14,15) and companion.exists():
            note=('Native static and elastic memory accounting differ, and saturated points also reflect admission and queueing effects.'
                  if number==14 else 'The sensitivity settings can change which requests complete; failed requests remain in the SLO denominators.')
            page.extend([r'\clearpage\section*{'+tex(f'Figure {number}: completion companion')+'}',
                         'Read this with the success-only latency means. '+note,
                         r'\begin{center}\includegraphics[width=\linewidth,height=0.72\textheight,keepaspectratio]{\detokenize{'+str(companion)+r'}}\end{center}'])
            assets.append({'figure':f'{number}-completion','file':companion.name,'sha256':hashlib.sha256(companion.read_bytes()).hexdigest()})
        migration=figures/'l4-figure15-migration-diagnostic.pdf'
        if number==15 and migration.exists():
            page.extend([r'\clearpage\section*{Additional migration-threshold diagnostic}',
                         'This is an extra implementation sensitivity check, not an original paper panel. '
                         'All threshold settings and results are retained; the predeclared primary value remains 0.01.',
                         r'\begin{center}\includegraphics[width=\linewidth,height=0.72\textheight,keepaspectratio]{\detokenize{'+str(migration)+r'}}\end{center}'])
            assets.append({'figure':'additional-migration','file':migration.name,'sha256':hashlib.sha256(migration.read_bytes()).hexdigest()})
    dispatch=figures/'l4-accepted-set-followup.pdf'
    if dispatch.exists():
        page.extend([r'\clearpage\section*{Exploratory Algorithm 2 dispatch follow-up}',
                     'The initial adapter limited each model to one accepted request per dispatch tick. '
                     'Algorithm 2 returns the full accepted set. This separately recorded variant dispatches '
                     'that set within the same memory bound, while retaining the backend-empty gate and late-work fallback. '
                     'It was tested at unchanged absolute SLOs first, then on the matched eightfold-load condition.',
                     'These single runs were selected after primary outcomes. Source version and execution order changed; '
                     'concurrent output parity remains unestablished. They do not replace the primary curves.',
                     r'\begin{center}\includegraphics[width=\linewidth,height=0.72\textheight,keepaspectratio]{\detokenize{'+str(dispatch)+r'}}\end{center}'])
        assets.append({'figure':'additional-dispatch','file':dispatch.name,'sha256':hashlib.sha256(dispatch.read_bytes()).hexdigest()})
    native_limit=figures/'l4-native-limit-followup.pdf'
    if native_limit.exists():
        page.extend([r'\clearpage\section*{Exploratory native concurrency-limit follow-up}',
                     'The primary adapter capped each engine at 128 running requests and the client at '
                     '512 in-flight requests. Telemetry showed these limits binding. This separate pair '
                     'uses the pinned backend\'s capacity-derived default and a client limit above the '
                     'entire offered trace. The 120-second intended-arrival timeout remains. Original '
                     'absolute SLOs were checked first. Both limits change, so their individual effects '
                     'are not isolated. These single trials do not replace the primary five-method grid.',
                     r'\begin{center}\includegraphics[width=\linewidth,height=0.72\textheight,keepaspectratio]{\detokenize{'+str(native_limit)+r'}}\end{center}'])
        assets.append({'figure':'additional-native-limits','file':native_limit.name,'sha256':hashlib.sha256(native_limit.read_bytes()).hexdigest()})
    page.append(r'\end{document}')
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='prism-atlas-') as temporary:
        root=Path(temporary);source=root/'atlas.tex';source.write_text('\n\n'.join(page)+'\n')
        for _ in range(2):
            result=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','atlas.tex'],
                                  cwd=root,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=90)
            if result.returncode:raise RuntimeError('PDF compilation failed:\n'+result.stdout[-6000:])
        shutil.copy2(root/'atlas.pdf',output)
    provenance={'pdf_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),'sweep_cases':completed,
                'supported_sweep_points':supported,'shared_plot_points':supported-completed,
                'planned_sweep_cases':planned,'assets':assets,'full_paper_reproduced':False,
                'audit_sha256':hashlib.sha256(audit_path.read_bytes()).hexdigest() if audit_path.exists() else None}
    output.with_suffix('.json').write_text(json.dumps(provenance,indent=2)+'\n')
    return provenance


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--figures',type=Path,default=Path('report/prism_figures'))
    p.add_argument('--out',type=Path,default=Path('report/prism_l4_atlas.pdf'))
    args=p.parse_args();result=build(args.figures,args.out)
    print(json.dumps({'output':str(args.out),'sweep_cases':result['sweep_cases'],'measured_figure_assets':len(result['assets'])}))


if __name__=='__main__':main()
