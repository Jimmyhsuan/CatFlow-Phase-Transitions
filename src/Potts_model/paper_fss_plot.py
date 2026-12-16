"""Combined-q susceptibility-peak FSS plots of saved PRE analysis inputs."""
from itertools import product
from pathlib import Path
import hashlib
import json

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .analysis_functions import exact_tc, scaling_variable, unique_output
from .paper_analysis import peak, linear_fit


def combined_q_fss(analysis_dir, output_root, *, qs=(2,3,4,5,6),
                   sources=('CatFlow','MC'), min_L=16, max_L=32,
                   q4_log_correction=True):
    """Fit shifts for the selected qs and sources and return the directory, figures, points and
    fits.

    Known theoretical scaling, displayed against 1/L; Tc is freely fitted.

    Error bars exhaust all 27 resamples of the three version clusters, with
    re-averaging curves and re-finding peaks. These errors omit grid/MC/ODE
    systematics. q>4 volume shifts are hypotheses, not phase-order evidence.
    """
    analysis_dir = Path(analysis_dir)
    settings = json.loads((analysis_dir/'settings.json').read_text())
    if max_L > settings['declared_L0']:
        raise ValueError('Fit range exceeds declared training L0')
    raw = pd.read_csv(analysis_dir/'raw_curves.csv')
    inputs = pd.read_csv(analysis_dir/'inputs.csv')
    for r in inputs.itertuples():
        if hashlib.sha256(Path(r.path).read_bytes()).hexdigest() != r.sha256:
            raise ValueError(f'Analysis input has changed: {r.path}')
    versions = settings['versions']
    if len(versions) != 3:
        raise ValueError('Requires the three recorded version clusters')
    draws = list(product(range(3), repeat=3))
    points, fit_rows, bootstrap_rows, figures = [], [], [], {}
    palette = ['tab:blue','tab:orange','tab:green','tab:red','tab:purple']
    markers = ['o','s','^','D','v']
    out = unique_output(output_root, 'Potts_combined_q_FSS', suffix='')
    out.mkdir(parents=True, exist_ok=False)
    for source in sources:
        fig, ax = plt.subplots(figsize=(10.8,7.6))
        handles=[]
        for q,color,marker in zip(qs,palette,markers):
            data=raw.loc[raw.q.eq(q)&raw.source.eq(source)&raw.L.between(min_L,max_L)]
            sizes=sorted(data.L.unique())
            if len(sizes)<3:
                raise ValueError(f'Insufficient sizes: {source}, q={q}')
            temperatures, peak_draws = [], []
            for L in sizes:
                runs=[data.loc[data.L.eq(L)&data.version.eq(v)].sort_values('Temperature') for v in versions]
                if any(r.empty for r in runs):
                    raise ValueError('Incomplete versions')
                t=runs[0].Temperature.to_numpy(float)
                if any(not np.array_equal(r.Temperature.to_numpy(float),t) for r in runs):
                    raise ValueError('Different grids across versions')
                values=np.stack([r.Susceptibility.to_numpy(float) for r in runs])
                p=peak(t,values.mean(axis=0))
                b=np.array([peak(t,values[list(draw)].mean(axis=0))['T'] for draw in draws])
                if p['status']!='ok' or not np.isfinite(b).all():
                    raise ValueError(f'Unresolved susceptibility peak: q={q}, {source}, L={L}')
                temperatures.append(p['T']);peak_draws.append(b)
                points.append(dict(q=q,source=source,L=L,inverse_L=1/L,
                    T_peak=p['T'],T_peak_cluster_bootstrap_se=b.std(ddof=0),
                    n_runs=3,n_boot=27,local_bracket_width=p['bracket_width']))
            L=np.asarray(sizes,float); y=np.array(temperatures)
            b=np.array(peak_draws)
            x,label=scaling_variable(L,q,q4_log_correction)
            fit=linear_fit(x,y)
            bootstrap=[linear_fit(x,b[:,i]) for i in range(len(draws))]
            se=np.std([f['intercept'] for f in bootstrap],ddof=0)
            fit_rows.append(dict(q=q,source=source,Tc_fit=fit['intercept'],
                Tc_cluster_bootstrap_se=se,Tc_exact=exact_tc(q),
                relative_error_pct=100*abs(fit['intercept']-exact_tc(q))/exact_tc(q),
                amplitude=fit['slope'],scaling=label,n_L=len(L),min_L=int(L.min()),
                max_L=int(L.max()),q4_log_correction=q4_log_correction if q==4 else False,
                training_L0_verified=False,paper_ready=False))
            for i,f in enumerate(bootstrap):
                bootstrap_rows.append(dict(source=source,q=q,draw_id=i,
                    versions=','.join(str(versions[j]) for j in draws[i]),
                    Tc_fit=f['intercept'],amplitude=f['slope']))
            ax.errorbar(1/L,y,yerr=b.std(axis=1,ddof=0),fmt=marker,color=color,
                markersize=5.5,capsize=3,elinewidth=1.,linestyle='none',zorder=3)
            # Inverse size 0 is the explicit thermodynamic-limit endpoint.
            u=np.linspace(0,1/min_L*1.05,400)
            xx=np.zeros_like(u)
            xx[1:]=scaling_variable(1/u[1:],q,q4_log_correction)[0]
            ax.plot(u,fit['intercept']+fit['slope']*xx,'--',color=color,lw=1.7)
            ax.plot(0,exact_tc(q),marker=marker,ms=8,mfc='white',mec=color,mew=1.6,zorder=4)
            train=np.flatnonzero(L==settings['declared_L0'])
            if len(train):
                ax.plot(1/L[train],y[train],'o',ms=15,mfc='none',mec='red',mew=1.8,zorder=5)
            handles.extend([Line2D([],[],marker=marker,color=color,ls='none',ms=6,label=f'q={q} data'),
                            Line2D([],[],marker=marker,color=color,mfc='white',mew=1.6,ls='none',ms=8,
                                   label=f'q={q} theoretical $T_c$')])
        handles.append(Line2D([],[],marker='o',mfc='none',mec='red',mew=1.8,ls='none',ms=14,
                              label=f'Training L={settings["declared_L0"]} (declared)'))
        ax.axvline(1/settings['declared_L0'],color='red',ls=':',lw=.8,alpha=.55)
        ax.set(xlabel='1/L',ylabel='Susceptibility peak T / J',
               title=f'{source}: Known theoretical L scaling, fit L={min_L}–{max_L}',
               xlim=(-.003,1/min_L*1.05))
        ax.grid(alpha=.25)
        ax.legend(handles=handles,loc='upper left',bbox_to_anchor=(1.02,1),borderaxespad=0,fontsize=8.5)
        fig.subplots_adjust(left=.09,right=.76,bottom=.15,top=.92)
        fig.text(.09,.045,
            r'$q=2: L^{-1};\ q=3: L^{-6/5};\ q=4: L^{-3/2}$'
            +(r'$(\ln L)^{3/4}$' if q4_log_correction else '')+r'$;\ q=5,6: L^{-2}$'
            '\nErrors: three-version cluster bootstrap; grid, equilibrium and ODE systematics excluded.',
            fontsize=8)
        stem=f'Potts_combined_q_FSS_{source}'
        fig.savefig(out/f'{stem}.png',dpi=180)
        fig.savefig(out/f'{stem}.pdf')
        figures[source]=fig
    pd.DataFrame(points).to_csv(out/'peak_points.csv',index=False)
    pd.DataFrame(fit_rows).to_csv(out/'Tc_known_scaling.csv',index=False)
    pd.DataFrame(bootstrap_rows).to_csv(out/'bootstrap_fits.csv',index=False)
    (out/'settings.json').write_text(json.dumps(dict(analysis_dir=str(analysis_dir.resolve()),
        qs=list(qs),sources=list(sources),min_L=min_L,max_L=max_L,
        q4_log_correction=q4_log_correction,
        fit_method='unweighted T_peak=Tc+a*x(L); theoretical x(L), free Tc and a',
        errors='all 27 three-version cluster bootstrap draws; not full uncertainties',
        reference='https://arxiv.org/abs/hep-lat/9607030',
        q_gt_4_volume_scaling_is_hypothesis=True,training_L0_verified=False),indent=2))
    return dict(output_dir=out,figures=figures,points=pd.DataFrame(points),fits=pd.DataFrame(fit_rows))
