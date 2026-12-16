"""Energy-free d/dT log-moment FSS; no known critical values enter fits."""
from pathlib import Path
import numpy as np
import pandas as pd
SOURCES=('MC','CatFlow')


def local_log_derivative(T,m2,half_width,degree):
    """Return d(log m2)/dT from local polynomial fits of the specified degree and half_width."""
    result=np.full(len(T),np.nan)
    for j,t in enumerate(T):
        if t-half_width<T[0]-1e-9 or t+half_width>T[-1]+1e-9:continue
        select=np.abs(T-t)<=half_width+1e-9
        if select.sum()<degree+3:continue
        x=(T[select]-t)/half_width
        design=np.vander(x,degree+1,increasing=True)
        coef,_,rank,_=np.linalg.lstsq(design,np.log(m2[select]),rcond=None)
        if rank==degree+1:result[j]=coef[1]/half_width
    return result


def resolved_peak(T,y,window=None,min_points=5):
    """Return the peak temperature, height and resolution status for y on T within window."""
    T,y=np.asarray(T,float),np.asarray(y,float)
    mask=np.isfinite(T)&np.isfinite(y)
    if window is not None:mask&=(T>=window[0])&(T<=window[1])
    indices=np.flatnonzero(mask)
    def fail(status):
        """Return a failed peak record with the supplied status and NaN temperature and height."""
        return dict(T_peak=np.nan,height=np.nan,status=status)
    if len(indices)<min_points:return fail('insufficient_points')
    j=int(np.argmax(y[indices]))
    if j in (0,len(indices)-1):return fail('boundary_peak')
    k=indices[j-1:j+2]
    if not np.all(np.diff(k)==1):return fail('gap_at_peak')
    scale=T[k[-1]]-T[k[0]];x=(T[k]-T[k[1]])/scale
    a,b,c=np.polyfit(x,y[k],2)
    if not np.isfinite([a,b,c]).all() or a>=0:return fail('nonconcave_peak')
    vertex=-b/(2*a)
    if not x[0]<=vertex<=x[-1]:return fail('vertex_outside_neighbors')
    height=a*vertex**2+b*vertex+c
    if height<=0:return fail('nonpositive_peak')
    return dict(T_peak=T[k[1]]+scale*vertex,height=height,status='ok')


def curves_and_peaks(panel,half_width,degree,window,draws=None):
    """Return the Dm and susceptibility curves and peaks by size for the selected panel draws."""
    curves,peaks=[],[]
    for L,(T,m2_runs,mabs_runs) in panel.items():
        use=np.arange(len(m2_runs)) if draws is None else draws
        m2,mabs=m2_runs[use].mean(axis=0),mabs_runs[use].mean(axis=0)
        derivative=local_log_derivative(T,m2,half_width,degree)
        dm=np.abs(derivative);X=L**2/T*(m2-mabs**2)
        dp,xp=resolved_peak(T,dm,window),resolved_peak(T,X,window)
        curves.append(pd.DataFrame(dict(L=L,T=T,m2=m2,mabs=mabs,signed_log_derivative=derivative,Dm=dm,X=X)))
        peaks.append(dict(L=L,Dm_max=dp['height'],T_Dm=dp['T_peak'],Dm_status=dp['status'],X_max=xp['height'],T_X=xp['T_peak'],X_status=xp['status']))
    return pd.concat(curves,ignore_index=True),pd.DataFrame(peaks).sort_values('L')


def fit_shift(sizes,temperatures,p):
    """Fit temperatures at sizes with fixed p and return Tc, amplitude, fit quality and status."""
    L,T=np.asarray(sizes,float),np.asarray(temperatures,float)
    bad=dict(Tc=np.nan,amplitude=np.nan,R2=np.nan,status='invalid_shift')
    if len(L)<3 or not np.isfinite(T).all() or not np.isfinite(p) or p<=0:return bad
    Lref=np.exp(np.log(L).mean());x=(L/Lref)**(-p)
    design=np.column_stack([np.ones(len(L)),x])
    coef,_,rank,_=np.linalg.lstsq(design,T,rcond=None)
    if rank<2 or np.linalg.cond(design)>1e10:return dict(bad,status='ill_conditioned_shift')
    total=np.sum((T-T.mean())**2)
    return dict(Tc=coef[0],amplitude=coef[1],Lref=Lref,R2=1-np.sum((T-design@coef)**2)/total if total>0 else np.nan,status='ok' if coef[0]>0 else 'nonpositive_Tc')


def fit_two_stage(peaks,sizes):
    """Estimate nu from Dm peaks at sizes and return the exponent and resulting Tc fit."""
    data=peaks.set_index('L').reindex(sizes)
    result=dict(n_L=len(sizes),p=np.nan,nu=np.nan,log_A=np.nan,R2_Dm=np.nan,Tc_X=np.nan,Tc_Dm=np.nan,R2_X=np.nan,status='unresolved_Dm_peaks')
    if len(sizes)<4:return dict(result,status='insufficient_sizes')
    if not data.Dm_status.eq('ok').all() or not np.isfinite(data.Dm_max).all():return result
    x,y=np.log(np.asarray(sizes,float)),np.log(data.Dm_max.to_numpy(float))
    p,log_A=np.polyfit(x,y,1)
    if not np.isfinite(p) or p<=1e-8:return dict(result,status='nonpositive_scaling_slope')
    total=np.sum((y-y.mean())**2)
    result.update(p=p,nu=1/p,log_A=log_A,R2_Dm=1-np.sum((y-log_A-p*x)**2)/total if total>0 else np.nan)
    dp=fit_shift(sizes,data.T_Dm,p);result['Tc_Dm']=dp['Tc'] if dp['status']=='ok' else np.nan
    if not data.X_status.eq('ok').all():return dict(result,status='unresolved_X_peaks')
    xp=fit_shift(sizes,data.T_X,p)
    result.update(Tc_X=xp['Tc'] if xp['status']=='ok' else np.nan,R2_X=xp['R2'],status=xp['status']);return result

def load_magnetization_csvs(data_dir,sizes,versions,model_tag,train_L,training_delta_T,inference_delta_T,ensemble_size):
    """Return validated magnetization moments and the file inventory for the requested sizes
    and runs.

    Read T, saved m2/abs(m) and provenance only; never energy or D2 exports.
    """
    from data_naming import observable_filename,resolve_csv_path
    root=Path(data_dir)
    keep={'Temperature','m2_mean','Magnetization','L','L0','source','model_tag','run_tag','training_delta_T','inference_delta_T','training_ensemble_size','n_samples'}
    records,inventory=[],[]
    for source in SOURCES:
        for L in sizes:
            for version in versions:
                tags=[f'{model_tag}_dTtrain{training_delta_T:g}_dTeval{inference_delta_T:g}_different_{version}_TrainL{train_L}',f'{model_tag}_different_{version}_TrainL{train_L}']
                canonical=root/'observables'/observable_filename(source,L,train_L,training_delta_T,ensemble_size,inference_delta_T,version)
                prefix='MC' if source=='MC' else 'Cat_Model'
                candidates=[canonical]+[resolve_csv_path(root/'observables'/f'Ising_Data_{prefix}_L{L}_{tag}.csv') for tag in tags]
                path=next((p for p in candidates if p.is_file()),None)
                row=dict(source=source,L=L,version=version,input_path=str(path.resolve()) if path else '',status='missing_file')
                if path is None:inventory.append(row);continue
                frame=pd.read_csv(path,usecols=lambda c:c in keep)
                expected=dict(L=L,L0=train_L,source=source,model_tag=model_tag,training_delta_T=training_delta_T,inference_delta_T=inference_delta_T,training_ensemble_size=ensemble_size)
                for key,value in expected.items():
                    if key not in frame:continue
                    valid=np.isclose(pd.to_numeric(frame[key],errors='coerce'),value) if isinstance(value,(int,float,np.integer)) else frame[key].eq(value)
                    if not np.all(valid):raise ValueError(f'Provenance mismatch {key}: {path}')
                if 'run_tag' in frame and not frame.run_tag.isin(tags).all():raise ValueError(f'Run tag mismatch: {path}')
                needed={'Temperature','m2_mean','Magnetization'}
                if not needed.issubset(frame):
                    row['status']='missing_saved_m2_or_abs_magnetization';inventory.append(row);continue
                out=frame[list(needed)].apply(pd.to_numeric,errors='coerce').rename(columns={'Temperature':'T','m2_mean':'m2','Magnetization':'mabs'})
                if (out.empty or not np.isfinite(out.to_numpy()).all() or out['T'].le(0).any() or out.m2.le(0).any() or out.m2.gt(1+1e-6).any() or out.mabs.lt(0).any() or out.mabs.gt(1+1e-6).any() or (out.m2-out.mabs**2).lt(-1e-6).any()):raise ValueError(f'Invalid moments: {path}')
                out['T']=out['T'].round(8)
                if out['T'].duplicated().any():raise ValueError(f'Duplicate temperatures: {path}')
                records.append(out.assign(source=source,L=L,version=version,input_path=str(path.resolve())))
                row.update(status='ok',n_T=len(out),Tmin=out['T'].min(),Tmax=out['T'].max());inventory.append(row)
    return (pd.concat(records,ignore_index=True) if records else pd.DataFrame(columns=['T','m2','mabs','source','L','version','input_path']),pd.DataFrame(inventory))


def prepare_panels(raw,sizes,versions,max_gap=.025):
    """Align raw data within max_gap and return panels, usable versions and coverage by size."""
    usable=[v for v in versions if all(not raw.loc[raw.source.eq(s)&raw.L.eq(L)&raw.version.eq(v)].empty for s in SOURCES for L in sizes)]
    if len(usable)<2:raise ValueError('Need >=2 complete versions across both sources/all sizes; inspect dm_inventory.')
    panels,coverage={},[]
    for source in SOURCES:
        panels[source]={}
        for L in sizes:
            frames=[raw.loc[raw.source.eq(source)&raw.L.eq(L)&raw.version.eq(v)].set_index('T').sort_index() for v in usable]
            common=np.array(sorted(set.intersection(*(set(f.index) for f in frames))))
            if len(common)<9 or np.max(np.diff(common))>max_gap+1e-9:raise ValueError(f'{source},L={L}: sparse common grid/gap > {max_gap}.')
            m2=np.stack([f.loc[common,'m2'].to_numpy(float) for f in frames]);mabs=np.stack([f.loc[common,'mabs'].to_numpy(float) for f in frames])
            panels[source][L]=(common,m2,mabs)
            coverage.append(dict(source=source,L=L,n_versions=len(usable),n_T=len(common),Tmin=common[0],Tmax=common[-1],max_gap=np.max(np.diff(common))))
    return panels,usable,pd.DataFrame(coverage)


def analyze(panels,*,half_width=.04,degree=3,window=None,n_boot=500,seed=20261202,bootstrap_min_valid=.8):
    """Bootstrap panels and return curves, peaks, fit summaries and bootstrap estimates."""
    if half_width <= 0 or degree < 1 or int(degree) != degree:
        raise ValueError('Need positive derivative width and integer degree >= 1.')
    if int(n_boot) != n_boot or n_boot < 2:
        raise ValueError('Need at least two bootstrap draws.')
    if window is not None and (len(window) != 2 or window[0] >= window[1]):
        raise ValueError('Temperature window must be increasing.')
    sizes=sorted(next(iter(panels.values())))
    n_runs=len(next(iter(next(iter(panels.values())).values()))[1])
    draws=np.random.default_rng(seed).integers(0,n_runs,size=(n_boot,n_runs))
    curves_all,peaks_all,summary,boot_all=[],[],[],[]
    for source,panel in panels.items():
        curves,peaks=curves_and_peaks(panel,half_width,degree,window)
        center=fit_two_stage(peaks,sizes);boot=[]
        for i,draw in enumerate(draws):
            _,pb=curves_and_peaks(panel,half_width,degree,window,draw)
            boot.append(dict(draw=i,source=source,**fit_two_stage(pb,sizes)))
        boot=pd.DataFrame(boot)
        center.update(source=source,half_width=half_width,n_versions=n_runs,bootstrap_requested=n_boot,
                      uncertainty_scope='fixed-checkpoint version clusters')
        for name in ('nu','Tc_X','Tc_Dm'):
            valid=boot.loc[np.isfinite(boot[name]),name] if n_boot else pd.Series(dtype=float)
            enough=n_boot>1 and len(valid)>=max(2,int(np.ceil(bootstrap_min_valid*n_boot)))
            center[name+'_bootstrap_valid']=len(valid)
            center[name+'_sd']=valid.std(ddof=1) if enough else np.nan
            center[name+'_ci_low']=valid.quantile(.025) if enough else np.nan
            center[name+'_ci_high']=valid.quantile(.975) if enough else np.nan
        center['bootstrap_status']=('ok' if n_boot>1 and center['Tc_X_bootstrap_valid']>=max(2,np.ceil(bootstrap_min_valid*n_boot))
                                    else 'insufficient_valid_resamples')
        curves_all.append(curves.assign(source=source));peaks_all.append(peaks.assign(source=source))
        summary.append(center);boot_all.append(boot)
    return dict(curves=pd.concat(curves_all,ignore_index=True),peaks=pd.concat(peaks_all,ignore_index=True),
                summary=pd.DataFrame(summary),bootstrap=pd.concat(boot_all,ignore_index=True))


def sensitivity(panels,widths=(.03,.04,.05),degree=3,window=None):
    """Repeat fits of panels over derivative widths and size selections and return their
    comparison table.
    """
    rows=[]
    for width in widths:
        for source,panel in panels.items():
            _,peaks=curves_and_peaks(panel,width,degree,window)
            sizes=sorted(panel)
            for omit in [None]+sizes:
                selected=[L for L in sizes if L!=omit]
                rows.append(dict(source=source,half_width=width,omitted_L=omit,
                                 sizes=','.join(map(str,selected)),**fit_two_stage(peaks,selected)))
    return pd.DataFrame(rows)


def plot_results(result):
    """Return figures of the curves, peaks and scaling fits stored in result."""
    import matplotlib.pyplot as plt
    colors={'MC':'#285F9C','CatFlow':'#EF8636'};figures=[]
    with plt.rc_context({'font.size':13,'axes.labelsize':18,'axes.grid':True,'grid.alpha':.25}):
        for source in SOURCES:
            c=result['curves'].loc[result['curves'].source.eq(source)]
            p=result['peaks'].loc[result['peaks'].source.eq(source)]
            fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
            for L,g in c.groupby('L'):
                axes[0].plot(g['T'],g.Dm,label=f'L={L}')
                axes[1].plot(g['T'],g.X,label=f'L={L}')
                hit=p.loc[p.L.eq(L)].iloc[0]
                if hit.Dm_status=='ok':axes[0].plot(hit.T_Dm,hit.Dm_max,'ko',ms=4)
                if hit.X_status=='ok':axes[1].plot(hit.T_X,hit.X_max,'ko',ms=4)
            axes[0].set(xlabel='T',ylabel=r'$D_m=|\partial_T\ln\langle m^2\rangle|$',title=f'{source}: temperature derivative')
            axes[1].set(xlabel='T',ylabel=r'$X_L=L^2(\langle m^2\rangle-\langle|m|\rangle^2)/T$',title=f'{source}: fluctuation peaks')
            for ax in axes:ax.legend(frameon=False)
            figures.append(fig);plt.show()
        fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
        for row in result['summary'].to_dict('records'):
            source,p=row['source'],row['p']
            points=result['peaks'].loc[result['peaks'].source.eq(source)].sort_values('L')
            good=points.Dm_status.eq('ok')
            axes[0].plot(points.loc[good,'L'],points.loc[good,'Dm_max'],'o',color=colors[source],label=source)
            if np.isfinite(row['nu']):
                L=points.L.to_numpy(float)
                axes[0].plot(L,np.exp(row['log_A'])*L**p,'--',color=colors[source],label=f'{source}: nu={row["nu"]:.4f}')
            if row['status']=='ok':
                L=points.L.to_numpy(float);Lref=np.exp(np.log(L).mean());x=(L/Lref)**(-p)
                fit=fit_shift(L,points.T_X,p);xx=np.linspace(0,x.max()*1.05,100)
                axes[1].plot(x,points.T_X,'o',color=colors[source])
                axes[1].plot(xx,fit['Tc']+fit['amplitude']*xx,'--',color=colors[source],label=f'{source}: Tc={fit["Tc"]:.5f}')
                axes[1].plot(0,fit['Tc'],'*',color=colors[source],ms=12)
            else:axes[1].plot([],[],color=colors[source],label=f'{source}: {row["status"]}')
        axes[0].set(xscale='log',yscale='log',xlabel='L',ylabel=r'$D_{m,\max}$',title='Leading scaling: slope = 1/nu')
        axes[1].set(xlabel=r'$(L/L_{ref})^{-1/\nu}$',ylabel=r'$T_X^*(L)$',title='Thermodynamic-limit intercept')
        for ax in axes:ax.legend(frameon=False)
        figures.append(fig);plt.show()
    return figures
