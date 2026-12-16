"""Read-only Potts PRE analyses of completed batches; no sampling or training.

Uncertainties are an exhaustive bootstrap of the three version clusters, not
chain/block uncertainties. q4 leading logarithms: Salas & Sokal, hep-lat/9607030,
Sec. 3.3. Subleading logarithms and heat-capacity backgrounds remain systematics.
"""
from itertools import product
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from scipy.stats import linregress
from .checkpoint_naming import resolve_recorded_checkpoint

from .analysis_functions import (
    exact_tc, load_batch_results, read_batch_jsd, read_diagnostic_manifest,
    unique_output,
)

THEORY = {
    2: dict(alpha=0., beta=1/8, gamma=7/4, nu=1.),
    3: dict(alpha=1/3, beta=1/9, gamma=13/9, nu=5/6),
    4: dict(alpha=2/3, beta=1/12, gamma=7/6, nu=2/3),
}
# y ~ L**s (ln L)**b; divide by (ln L)**b before fitting s.
Q4_LOG_POWERS = dict(D2=-.75, Magnetization=-1/16,
                     Susceptibility=-1/8, Capacity=-1.5)
OBSERVABLES = ['D2', 'Magnetization', 'Susceptibility', 'Capacity', 'm2_mean']


def peak(t, values, method='quadratic'):
    """Return the peak temperature, height, grid maximum, bracket and status for values on t
    using method.

    Interior peak and its local bracket; bracket is not an uncertainty.
    """
    t, y = np.asarray(t, float), np.asarray(values, float)
    if (len(t) < 5 or not np.isfinite(t).all() or not np.isfinite(y).all()
            or np.any(np.diff(t) <= 0)):
        return dict(T=np.nan, height=np.nan, status='invalid_curve', grid_T=np.nan,
                    bracket_width=np.nan)
    i = int(y.argmax())
    result = dict(T=np.nan, height=np.nan, status='boundary', grid_T=t[i],
                  bracket_width=np.nan)
    if np.allclose(y, y[0], rtol=1e-12, atol=0):
        return {**result, 'status': 'flat'}
    if i in (0, len(t)-1):
        return result
    result.update(bracket_width=t[i+1]-t[i-1])
    if method == 'grid':
        return {**result, 'T': t[i], 'height': y[i], 'status': 'ok'}
    if method != 'quadratic':
        raise ValueError('Unknown peak method')
    scale = t[i+1]-t[i-1]
    u = (t[i-1:i+2]-t[i])/scale
    a, b, c = np.polyfit(u, y[i-1:i+2], 2)
    if a < 0 and u[0] <= -b/(2*a) <= u[-1]:
        result.update(T=t[i]+scale*(-b/(2*a)), height=c-b*b/(4*a), status='ok')
    else:
        result['status'] = 'unresolved'
    return result


def linear_fit(x, y):
    """Fit y against x and return coefficients, standard errors and fit status."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() != len(x) or len(x) < 3 or np.ptp(x) == 0:
        return dict(slope=np.nan, intercept=np.nan, slope_se=np.nan,
                    intercept_se=np.nan, r2=np.nan, rmse=np.nan, status='invalid_fit')
    r = linregress(x, y)
    return dict(slope=r.slope, intercept=r.intercept, slope_se=r.stderr,
                intercept_se=r.intercept_stderr, r2=r.rvalue**2,
                rmse=float(np.sqrt(np.mean((y-r.intercept-r.slope*x)**2))), status='ok')


def power_fit(sizes, values, log_power=0.):
    """Fit values against sizes in log space after the log_power correction and return
    regression statistics.
    """
    sizes, values = np.asarray(sizes, float), np.asarray(values, float)
    if np.any(values <= 0):
        return linear_fit([], [])
    return linear_fit(np.log(sizes), np.log(values)-log_power*np.log(np.log(sizes)))


def curve_points(curves, q, source, draw=None, method='quadratic'):
    """Extract peaks and critical observables by size from curves for the selected q, source
    and draw.
    """
    rows = []
    for (cq, cs, L), data in sorted(curves.items()):
        if (cq, cs) != (q, source):
            continue
        t, a = data['T'], data['values']
        avg = (a if draw is None else a[list(draw)]).mean(axis=0)
        row = dict(q=q, source=source, L=L, n_T=len(t), n_versions=len(a))
        for k in ['D2', 'Susceptibility', 'Capacity']:
            y = avg[:, OBSERVABLES.index(k)]
            p = peak(t, np.abs(y) if k == 'D2' else y, method)
            row.update({f'{k}_{name}': v for name, v in p.items()})
        tc = exact_tc(q)
        # Exact Tc is an explicit benchmark for M(Tc), never an input to Tc fit.
        row['M_Tc'] = (np.interp(tc, t, avg[:, 1]) if t[0] <= tc <= t[-1] else np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def estimate(points, q, correction='pure', min_L=16):
    """Return exponent and Tc estimates for points at q using the specified correction and size
    cutoff.

    All continuous exponents and Tc share this draw's covariance nu.
    """
    d = points.loc[points.L >= min_L].sort_values('L')
    L = d.L.to_numpy(float)
    info = dict(q=q, source=d.source.iloc[0] if len(d) else '', correction=correction,
                min_L=min_L, max_L=int(L.max()) if len(L) else np.nan, n_L=len(L),
                fit_sizes=','.join(str(int(x)) for x in L))
    rows = []
    def add(name, value, fit, model, status=None):
        """Append the named estimate, fit errors, model and status to the current results."""
        theory = THEORY.get(q, {}).get(name, exact_tc(q) if name == 'Tc' else np.nan)
        if q > 4 and name in ['p_C','p_chi']:
            theory = 2.  # Asymptotic volume-scaling benchmark, not an inferred order.
        rows.append({**info, 'quantity': name, 'estimate': value, 'theory': theory,
                     'relative_error_pct': (100*abs(value-theory)/abs(theory)
                                            if np.isfinite(theory) and theory != 0 else np.nan),
                     'model': model, 'r2': fit['r2'], 'rmse': fit['rmse'],
                     'conditional_slope_se': fit['slope_se'],
                     'conditional_intercept_se': fit['intercept_se'],
                     'status': status or fit['status']})
    logs = Q4_LOG_POWERS if q == 4 and correction == 'leading_log' else {}
    if q > 4:
        for obs, name in [('Capacity','p_C'), ('Susceptibility','p_chi')]:
            f = power_fit(L, d[f'{obs}_height'])
            add(name, f['slope'], f, f'{obs}_peak ~ L^p; effective, not phase-order proof')
        f = linear_fit(L**-2, d.Susceptibility_T)
        add('Tc', f['intercept'], f, 'Tchi_peak = Tc + a L^-2; first-order hypothesis')
        return pd.DataFrame(rows)
    fnu = power_fit(L, d.D2_height, logs.get('D2', 0.))
    p = fnu['slope']
    nu = 1/p if np.isfinite(p) and p > 0 else np.nan
    add('nu', nu, fnu, 'D2_peak ~ L^(1/nu) (ln L)^b',
        fnu['status'] if np.isfinite(nu) else 'invalid_nu')
    for obs, name, sign in [('Magnetization','beta',-1), ('Susceptibility','gamma',1),
                            ('Capacity','alpha',1)]:
        if q == 2 and name == 'alpha':
            # Estimate amplitude/background, never manufacture an alpha estimate.
            f = linear_fit(np.log(L), d.Capacity_height)
            add('C_log_A', f['slope'], f, 'C_peak = A ln L + B')
            add('C_log_B', f['intercept'], f, 'C_peak = A ln L + B')
            if len(L) >= 4:
                X = np.column_stack([np.ones(len(L)), np.log(L), 1/L])
                b = np.linalg.lstsq(X, d.Capacity_height, rcond=None)[0]
                rows.append({**rows[-1], 'quantity': 'C_log_A_with_1L', 'estimate': b[1],
                             'model': 'C_peak = A ln L + B + c/L',
                             'r2': np.nan, 'rmse': float(np.sqrt(np.mean((X@b-d.Capacity_height)**2))),
                             'conditional_slope_se': np.nan, 'conditional_intercept_se': np.nan})
            continue
        values = d.M_Tc if name == 'beta' else d[f'{obs}_height']
        f = power_fit(L, values, logs.get(obs, 0.))
        add(name, sign*f['slope']*nu, f, f'{obs} ~ L^s (ln L)^b; exponent = sign*s*nu',
            f['status'] if np.isfinite(nu) else 'invalid_nu')
    x = L**(-p) * (np.log(L)**.75 if logs else 1.) if np.isfinite(p) else L*np.nan
    f = linear_fit(x, d.Susceptibility_T)
    add('Tc', f['intercept'], f, 'Tchi_peak = Tc + a L^(-1/nu)' + (' (ln L)^(3/4)' if logs else ''))
    return pd.DataFrame(rows)


def load_inputs(data_dir, qs, sizes, versions, declared_L0):
    """Validate selected batches and return curves, file inventory, records, observables and
    divergences.
    """
    index = list(Path(data_dir).rglob('*.csv'))
    curves, inputs, records, frames, jsds = {}, [], [], [], []
    digest_cache = {}
    for q, L in product(qs, sizes):
        gathered = {'MC': [], 'CatFlow': []}
        grids = {'MC': [], 'CatFlow': []}
        for version in versions:
            record = load_batch_results(data_dir, q, L, version, train_L=declared_L0,
                model_tag='v1', training_delta_t=None, inference_delta_t=.01, J=1., _file_index=index)
            if record is None:
                raise ValueError(f'Missing complete new batch: q={q}, L={L}, version={version}')
            checkpoint = resolve_recorded_checkpoint(record['checkpoint_path'])
            if checkpoint not in digest_cache:
                digest_cache[checkpoint] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            recorded_digest = record.get('checkpoint_sha256')
            has_digest = pd.notna(recorded_digest) and bool(recorded_digest)
            if has_digest and recorded_digest != digest_cache[checkpoint]:
                raise ValueError(f'Checkpoint hash mismatch: {checkpoint}')
            records.append(record)
            for source, prefix in [('MC','mc'), ('CatFlow','cat')]:
                path = Path(record[f'{prefix}_observables_path'])
                d = pd.read_csv(path).sort_values('Temperature').reset_index(drop=True)
                for key, val in [('q',q), ('L',L), ('L0',declared_L0), ('version',version),
                                 ('source',source), ('batch_id',record['batch_id'])]:
                    if key not in d or not d[key].eq(val).all():
                        raise ValueError(f'Identity mismatch {key}: {path}')
                if not d.n_samples.eq(1500).all() or not d.D2_status.eq('ok').all():
                    raise ValueError(f'Sample count or D2 invalid: {path}')
                if not np.isfinite(d[OBSERVABLES].to_numpy()).all():
                    raise ValueError(f'Nonfinite observables: {path}')
                gathered[source].append(d[OBSERVABLES].to_numpy(float))
                grids[source].append(d.Temperature.to_numpy(float))
                frames.append(d.assign(input_path=str(path)))
                inputs.append(dict(q=q, L=L, version=version, source=source,
                    path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    batch_id=record['batch_id'], batch_manifest_path=record['batch_manifest_path'],
                    checkpoint_path=str(checkpoint), checkpoint_sha256=digest_cache[checkpoint],
                    generation_checkpoint_digest_recorded=has_digest,
                    checkpoint_binding=('recorded_digest_verified' if has_digest else
                                        'recorded_path_only_generation_digest_absent'),
                    declared_L0=declared_L0, training_L0_verified=False, n_T=len(d),
                    n_samples_per_T=1500))
            j = read_batch_jsd(record)
            if not np.array_equal(grids['MC'][-1], grids['CatFlow'][-1]) or not np.allclose(
                    j.Temperature, grids['MC'][-1], rtol=0, atol=1e-12):
                raise ValueError('MC/CF/JSD temperature mismatch')
            jsds.append(j.assign(version=version))
        for source in gathered:
            if any(not np.array_equal(t, grids[source][0]) for t in grids[source]):
                raise ValueError('Runs have different grids; cannot silently average/interpolate')
            curves[q,source,L] = dict(T=grids[source][0], values=np.stack(gathered[source]))
    return curves, pd.DataFrame(inputs), records, pd.concat(frames), pd.concat(jsds)


def distribution_checks(records):
    """Return histogram sensitivity checks for records without classifying the transition."""
    rows = []
    for record in records:
        for source in ['MC', 'CatFlow']:
            diag = read_diagnostic_manifest(record, source)
            for row in diag.itertuples(index=False):
                path = Path(row.distribution_path)
                with np.load(path, allow_pickle=False) as a:
                    if str(a['batch_id']) != record['batch_id']:
                        raise ValueError(f'Diagnostic batch mismatch: {path}')
                    e = np.asarray(a['energy_per_spin'], float)
                    m = np.asarray(a['magnetization_per_spin'], float)
                    if e.shape != m.shape or len(e) != 1500 or not np.isfinite([e,m]).all():
                        raise ValueError(f'Invalid paired samples: {path}')
                    base = dict(q=int(record['q']), L=int(record['L']), source=source,
                        version=int(record['version']), phase=row.phase, Temperature=row.Temperature,
                        n_samples=len(e), input_path=str(path), batch_id=record['batch_id'],
                        energy_mean=e.mean(), m_mean=m.mean(),
                        energy_sample_se_iid_assumption_only=e.std(ddof=1)/np.sqrt(len(e)),
                        equilibrium_verified=False, chain_series_available=False)
                if int(record['q']) <= 4:
                    rows.append(base)
                    continue
                for bins in [20, 40, 80]:
                    counts, edges = np.histogram(e, bins=bins)
                    centers = (edges[1:]+edges[:-1])/2
                    smooth = gaussian_filter1d(counts.astype(float), sigma=1.)
                    candidates, props = find_peaks(smooth, prominence=.1*smooth.max(), distance=2)
                    # Boundary modes are not identifiable by this conservative detector.
                    out = {**base, 'bins': bins, 'smoothing_sigma_bins': 1.,
                           'n_prominent_interior_modes': len(candidates),
                           'screen_status': 'no_two_resolved_interior_modes',
                           'mode_separation_screen_only': np.nan, 'valley_peak_ratio': np.nan}
                    if len(candidates) >= 2:
                        a, b = sorted(candidates[np.argsort(props['prominences'])[-2:]])
                        ratio = smooth[a:b+1].min()/min(smooth[a],smooth[b])
                        out.update(screen_status='two_mode_candidate_requires_physical_validation',
                                   mode_separation_screen_only=centers[b]-centers[a],
                                   valley_peak_ratio=ratio)
                    rows.append(out)
    return pd.DataFrame(rows)


def stability_summary(fits, sensitivity):
    """Rank systematic effects from fits and sensitivity relative to run errors, not p-values."""
    rows = []
    names = ['nu','Tc','alpha','beta','gamma','C_log_A','p_C','p_chi']
    for (q,source,correction,quantity), group in fits.loc[
            fits.quantity.isin(names)].groupby(['q','source','correction','quantity']):
        base = group.sort_values('min_L').iloc[0]
        s = sensitivity.loc[sensitivity.q.eq(q) & sensitivity.source.eq(source)
            & sensitivity.correction.eq(correction) & sensitivity.quantity.eq(quantity)
            & sensitivity.min_L.eq(base.min_L) & sensitivity.peak_method.eq('grid')]
        window_shift = float((group.estimate-base.estimate).abs().max())
        grid_shift = float(s.delta_from_quadratic.abs().max())
        scale = float(base.run_bootstrap_se)
        rows.append(dict(q=q,source=source,correction=correction,quantity=quantity,
            estimate=base.estimate,run_bootstrap_se=scale,
            max_window_shift=window_shift,grid_vs_quadratic_shift=grid_shift,
            max_window_shift_over_run_se=window_shift/scale if scale>0 else np.nan,
            grid_shift_over_run_se=grid_shift/scale if scale>0 else np.nan,
            diagnostic_only_not_significance=True,
            action=('inspect local T refinement and peak stability' if grid_shift>scale else
                    'inspect finite-size/model corrections and more independent runs'
                    if window_shift>scale else
                    'no automatic resampling request; provenance and MC validation still needed')))
    return pd.DataFrame(rows)


def run_analysis(data_dir, output_root, qs=(2,3,4,5,6), sizes=(16,20,24,28,32),
                 versions=(1,2,3), declared_L0=32, min_sizes=(16,20,24)):
    """Analyze data_dir in a fresh directory and return its path and tables without altering
    inputs.
    """
    if any(L > declared_L0 for L in sizes):
        raise ValueError('Formal fit sizes must not exceed declared L0')
    if len(versions) != 3 or len(set(versions)) != 3:
        raise ValueError('This exact version-bootstrap requires three distinct runs')
    curves, inputs, records, raw, jsd = load_inputs(data_dir, qs, sizes, versions, declared_L0)
    estimates, points, draws, sensitivity, curves_rows = [], [], [], [], []
    # Exhaust all 3^3 ordered draws; duplicates carry their proper probability.
    resamples = list(product(range(len(versions)), repeat=len(versions)))
    for q, source in product(qs, ['MC','CatFlow']):
        pt = curve_points(curves, q, source)
        points.append(pt)
        boot_points = [curve_points(curves, q, source, draw) for draw in resamples]
        corrections = ['pure','leading_log'] if q == 4 else ['pure']
        for correction, min_L in product(corrections, min_sizes):
            result = estimate(pt, q, correction, min_L)
            estimates.append(result)
            for draw_id, draw in enumerate(resamples):
                b = estimate(boot_points[draw_id], q, correction, min_L)
                draws.append(b.assign(draw_id=draw_id, draw=','.join(str(versions[x]) for x in draw)))
            for method in ['grid','quadratic']:
                s = estimate(curve_points(curves,q,source,method=method),q,correction,min_L)
                sensitivity.append(s.assign(peak_method=method))
        for (cq,cs,L), data in curves.items():
            if (cq,cs) == (q,source):
                avg=data['values'].mean(axis=0)
                for i,T in enumerate(data['T']):
                    curves_rows.append(dict(q=q,source=source,L=L,Temperature=T,
                                            **dict(zip(OBSERVABLES,avg[i]))))
    fits, boot = pd.concat(estimates, ignore_index=True), pd.concat(draws, ignore_index=True)
    keys = ['q','source','correction','min_L','quantity']
    stats = []
    for key, d in boot.groupby(keys):
        valid = d.loc[d.status.eq('ok') & np.isfinite(d.estimate), 'estimate']
        complete = len(valid) == len(resamples)
        stats.append(dict(zip(keys,key)) | dict(
            n_boot_valid=len(valid), n_boot_total=len(resamples),
            run_bootstrap_se=float(valid.std(ddof=0)) if complete else np.nan,
            run_bootstrap_p025=float(valid.quantile(.025)) if complete else np.nan,
            run_bootstrap_p975=float(valid.quantile(.975)) if complete else np.nan,
            uncertainty_status='three_version_cluster_bootstrap_only' if complete else 'invalid_bootstrap_draws'))
    fits = fits.merge(pd.DataFrame(stats), on=keys)
    fits['training_L0_verified'] = False
    fits['paper_ready'] = False
    fits['nu_method'] = np.where(fits.q.le(4), 'paired_covariance_k2', 'not_continuous')
    sensitivity = pd.concat(sensitivity,ignore_index=True)
    base = fits[keys+['estimate']].rename(columns={'estimate':'quadratic_estimate'})
    sensitivity = sensitivity.merge(base,on=keys)
    sensitivity['delta_from_quadratic'] = sensitivity.estimate-sensitivity.quadratic_estimate
    diagnostics = distribution_checks(records)
    jsd_summary = jsd.groupby(['q','L','Temperature']).agg(
        JSD_E_mean=('JSD_E','mean'),JSD_E_run_sem=('JSD_E','sem'),
        JSD_M_mean=('JSD_M','mean'),JSD_M_run_sem=('JSD_M','sem'),n_runs=('version','nunique')).reset_index()
    jsd_summary['uncertainty_scope'] = 'between_three_runs_only; no ESS or bias correction'
    table1 = fits.loc[fits.source.eq('CatFlow') & fits.q.le(4) & fits.min_L.eq(min(min_sizes))
        & (fits.quantity.isin(['alpha','beta','gamma','nu']))
        & (fits.correction.eq('leading_log') | (fits.q.ne(4) & fits.correction.eq('pure')))].copy()
    if 2 in qs:
        alpha = table1.loc[table1.q.eq(2) & table1.quantity.eq('nu')].copy()
        alpha['quantity']='alpha'; alpha['estimate']=np.nan; alpha['theory']=0.
        alpha['relative_error_pct']=np.nan
        for col in ['run_bootstrap_se','run_bootstrap_p025','run_bootstrap_p975',
                    'conditional_slope_se','conditional_intercept_se','r2','rmse']:
            alpha[col]=np.nan
        alpha['model']='C_peak=A ln L+B; amplitudes in q2_specific_heat.csv'
        alpha['status']='log_hypothesis_tested; alpha_not_freely_estimated'
        alpha['n_boot_valid']=0
        alpha['uncertainty_status']='not_estimated_log_hypothesis_only'
        alpha['nu_method']='not_applicable_to_log_hypothesis'
        table1=pd.concat([table1,alpha],ignore_index=True)
    out = unique_output(output_root,'Potts_PRE_analysis',suffix='')
    out.mkdir(parents=True,exist_ok=False)
    tables = dict(inputs=inputs, raw_curves=raw, mean_curves=pd.DataFrame(curves_rows),
        peaks=pd.concat(points,ignore_index=True), fits=fits, bootstrap_draws=boot,
        peak_method_sensitivity=sensitivity, distribution_diagnostics=diagnostics,
        jsd_summary=jsd_summary, table1_draft=table1.sort_values(['q','quantity']),
        q2_specific_heat=fits.loc[fits.quantity.str.startswith('C_log')],
        tc_summary=fits.loc[fits.quantity.eq('Tc')],
        first_order_screen=fits.loc[fits.q.gt(4)],
        stability_actions=stability_summary(fits,sensitivity))
    for name, table in tables.items():
        table.to_csv(out/f'{name}.csv',index=False)
    manifest=dict(qs=list(qs),sizes=list(sizes),versions=list(versions),declared_L0=declared_L0,
        training_L0_verified=False,min_sizes=list(min_sizes),
        resampling='all 27 ordered resamples of the three complete version clusters, shared across L and observables',
        reference='https://arxiv.org/abs/hep-lat/9607030',q4_log_powers=Q4_LOG_POWERS,
        no_new_sampling=True, no_training=True,
        analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'settings.json').write_text(json.dumps(manifest,indent=2))
    report = ['# Potts PRE — executed existing-data analysis',
        f'Output: {out}',
        'Completed: strict completed-batch inputs and hashes, D2/chi/C peaks, common covariance nu for all continuous exponents and Tc, full-pipeline version-cluster bootstrap, Lmin=16/20/24 sensitivity, grid/quadratic sensitivity, q2 logarithmic heat capacity with optional 1/L background, q4 pure/leading-log comparison, JSD run SEM, q5/6 effective peak scaling and conservative histogram screening.',
        'No sampling, training or changes to input data. All reported bootstrap errors are conditional on just three runs, the observed grid and the chosen model. No MC ESS, equilibrium, ODE convergence or temperature refinement is established.',
        'Training L0=32 is declared, not verified from old checkpoints. Some early q2 batches have no generation-time checkpoint digest; inputs.csv distinguishes recorded_digest_verified from recorded_path_only_generation_digest_absent. The computed current SHA-256 is not a retrospective generation-time digest. Every fit is restricted to L<=32. All paper_ready flags remain False.',
        'q2 alpha is not manufactured as 0 +/- 0: test C=A ln L+B and inspect amplitude/window stability. Table1 alpha estimate remains NaN.',
        'q4 leading multiplicative logs are a sensitivity model, not evidence that asymptotic scaling or all subleading corrections have been resolved. Majority-state susceptibility is used consistently; its asymptotic connection remains a physical assumption.',
        'q5/6 histogram candidates are not validated coexistence, and mode separation is not a latent heat estimate. No equal-weight search or thermodynamic latent-heat extrapolation is justified by these four diagnostic temperatures alone.',
        'Still needed: training provenance; chain-resolved equilibrium/autocorrelation diagnostics; more independent runs or local temperature refinement if present stability tables require them; validated coexistence data if first-order claims are retained.',
        'Reference for q4 leading logs: Salas & Sokal, https://arxiv.org/abs/hep-lat/9607030, Sec. 3.3. D2 thermal log power is inferred from the thermal scaling variable; CF covariance remains a proxy.']
    (out/'analysis_report.md').write_text('\n\n'.join(report)+'\n')
    return {'output_dir': out, **tables}
