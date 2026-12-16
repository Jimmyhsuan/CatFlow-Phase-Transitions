"""Size scaling on fresh runs. Treat the whole temperature sweep as a unit."""
from itertools import product

import numpy as np
import pandas as pd

import dm_fss_analysis as dm
from .runs import SOURCES, peak, relative


def aligned_runs(g, sizes):
    """Return versions shared by the selected sizes in g after validating run and seed
    alignment.
    """
    versions = g.versions(sizes[0])
    if len(versions) < 2:
        raise ValueError('Need at least two independent versions')
    for L in sizes:
        if g.versions(L) != versions:
            raise ValueError('Select the same versions at every size')
        if any(g.frames[L,v,'MC'].seed.iloc[0] != g.frames[sizes[0],v,'MC'].seed.iloc[0] for v in versions):
            raise ValueError('A version has different seed labels across sizes')
    return versions


def shift(q, inverse_L):
    """Return the theoretical shift for q at inverse_L, including the q=4 logarithmic
    correction.
    """
    x = np.asarray(inverse_L, float)
    p = {None:1.,2:1.,3:6/5,4:1.5,5:2.,6:2.}[q]
    y = x**p
    if q == 4:
        y *= (-np.log(np.where(x > 0, x, 1)))**.75
    return y


def theory(g, sizes):
    """Fit the theoretical shift for g at sizes and return fit and peak tables with resampling
    errors.
    """
    if len(sizes) < 3:
        raise ValueError('Need three or more sizes for a shift fit')
    n = len(aligned_runs(g, sizes))
    x = shift(g.q, 1/np.array(sizes))
    if g.q is None:
        draws = [np.delete(np.arange(n), i) for i in range(n)]
        scale = np.sqrt(n-1)
        method = 'delete-one jackknife'
    elif n <= 4:
        draws = np.array(list(product(range(n), repeat=n)))
        scale = 1.
        method = 'exhaustive bootstrap'
    else:
        draws = np.random.default_rng(20261202).integers(0, n, size=(1000,n))
        scale = 1.
        method = 'sampled bootstrap'
    rows, peaks = [], []
    for source in SOURCES:
        estimates = []
        for L in sizes:
            t = g.grid(L)
            curves = g.values(L, source, 'Susceptibility')
            if g.q is None:
                values = np.array([peak(t, curve)['T'] for curve in curves])
                points = [values.mean(), *values[draws].mean(axis=1)]
            else:
                points = [peak(t, curves[idx].mean(axis=0))['T'] for idx in [np.arange(n), *draws]]
            estimates.append(points)
        observed, *replicas = np.array(estimates).T
        if not np.isfinite(observed).all():
            raise ValueError(f'{source} has an unresolved susceptibility peak')
        replicas = np.array(replicas)
        valid = replicas[np.isfinite(replicas).all(axis=1)]
        slope, tc = np.polyfit(x, observed, 1)
        ok = len(valid) >= .8 * len(replicas) and (g.q is not None or len(valid)==n)
        tsd = scale * np.std(valid, axis=0) if ok else np.full(len(sizes),np.nan)
        tc_sd = scale * np.std(np.polyfit(x,valid.T,1)[1]) if ok else np.nan
        rows.append(dict(group=g.name,model=g.model,source=source,exact=g.tc,Tc=tc,
                         Tc_sd=tc_sd,amplitude=slope,n_runs=n,method=method,
                         valid_draws=len(valid),total_draws=len(replicas)))
        peaks.extend(dict(group=g.name,source=source,L=L,T_peak=t,T_sd=e)
                     for L,t,e in zip(sizes,observed,tsd))
    rows[1]['error_vs_MC_pct'] = relative(rows[1]['Tc'], rows[0]['Tc'])
    return pd.DataFrame(rows),pd.DataFrame(peaks)


def exponent_fits(g, sizes, result):
    """Return exponent summaries and scaling points from the same draws as the Tc fits for g."""
    sizes = np.asarray(sizes)
    versions = aligned_runs(g,sizes)
    logL = np.log(sizes)
    settings = result['settings']
    n = len(versions)
    draws = (np.random.default_rng(settings['seed']).integers(0,n,(settings['ising_bootstrap'],n))
             if g.q is None else np.array(list(product(range(n),repeat=n))))
    ddof = int(g.q is None)
    powers = [-1/16, -1/8, -.75] if settings['q4_log_correction'] else [0.,0.,0.]
    if not all(g.grid(L)[0] <= g.tc <= g.grid(L)[-1] for L in sizes):
        raise ValueError('The exact Tc is outside the sampled grid for m(Tc)')
    summary, points = [], []
    for source in SOURCES:
        def by_source(key):
            """Return the rows of result identified by key for the current source."""
            df = result[key]
            return df[df.source==source]
        pk = by_source('peaks').set_index('L').loc[sizes]
        bp = by_source('bootstrap_peaks')
        def sample_matrix(key):
            """Return the bootstrap matrix for key ordered by draw and lattice size."""
            return bp.pivot(index='draw',columns='L',values=key).loc[range(len(draws)),sizes].to_numpy()
        m = np.array([[np.interp(g.tc, g.grid(L), g.frames[L,v,source].Magnetization)
                       for L in sizes] for v in versions])
        values = [m.mean(0), pk.X_max.to_numpy(), pk.Dm_max.to_numpy()]
        replicas = [m[draws].mean(1), sample_matrix('X_max'), sample_matrix('Dm_max')]
        slopes = []
        for name, val, boot, lp in zip(['m_Tc','chi_max','Dm_max'], values, replicas, powers):
            if np.any(val<=0) or not np.isfinite(val).all():
                raise ValueError(f'Invalid {name} at a fitted size')
            with np.errstate(invalid='ignore',divide='ignore'):
                y = np.log(np.vstack([val,boot])) - lp*np.log(logL)
            y[~np.isfinite(y)] = np.nan
            line = np.polyfit(logL, y.T, 1)
            slopes.append(line[0])
            for L, yy, xx in zip(sizes, y[0],logL):
                points.append(dict(source=source,observable=name,L=L,lnL=xx,y=yy,
                                   fit=np.polyval(line[:,0],xx),log_power=lp))
        with np.errstate(divide='ignore',invalid='ignore'):
            nu = np.where(slopes[2]>0,1/slopes[2],np.nan)
        if not np.isclose(nu[0], by_source('summary').nu.iloc[0]):
            raise ArithmeticError('Inconsistent Dm scaling and two-stage fit')
        valid = by_source('bootstrap').set_index('draw').loc[range(len(draws))].status.eq('ok').to_numpy()
        for name,vals in [('beta_over_nu',-slopes[0]),('gamma_over_nu',slopes[1]),
                          ('nu',nu),('beta',-slopes[0]*nu),('gamma',slopes[1]*nu)]:
            sample = vals[1:][valid & np.isfinite(vals[1:])]
            sd = sample.std(ddof=ddof) if len(sample)>=.8*len(draws) else np.nan
            summary.append(dict(group=g.name,source=source,quantity=name,estimate=vals[0],sd=sd,
                                n_valid=len(sample),n_draws=len(draws)))
    return pd.DataFrame(summary),pd.DataFrame(points)


def fitted_nu(g, sizes, root, manifest, logs=False, count=500):
    """Validate group g and the selected sizes and return the two-stage Dm and Tc analysis for
    manifest.
    """
    if len(sizes)<4 or g.L0!=32 or g.q in (5,6):
        raise ValueError('Dm fits use L0=32, four or more sizes and a continuous transition')
    versions = aligned_runs(g,sizes)
    if g.q and len(versions)>4:
        raise ValueError('Select at most four Potts versions for exhaustive resampling')
    if any(np.diff(g.grid(L)).max()>.02500001 for L in sizes):
        raise ValueError('Use a denser temperature grid to estimate derivatives')
    result = dm.analyze(root,[g.model],sizes=sizes,manifest_path=manifest,
                        q4_log_correction=logs,ising_bootstrap=count)
    return result
