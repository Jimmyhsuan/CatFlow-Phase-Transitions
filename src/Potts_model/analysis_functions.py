"""Potts analysis, storage and experiment selection. Square lattice, PBC.

Covariance estimates use paired total energy and majority-state magnetization.
CatFlow covariance is a proxy; regression errors are not sampling errors.
"""

"""Susceptibility-peak FSS for the square-lattice ferromagnetic Potts model.

Hamiltonian: H = -J sum_<ij> delta(s_i, s_j), k_B = 1, periodic boundaries.
See FSS_potts.ipynb for parameters, assumptions, and references.
"""

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import linregress


def validate_q(q):
    """Validate the number of Potts states q and return it as an integer."""
    if isinstance(q, (bool, np.bool_)) or not isinstance(q, (int, np.integer)) or q < 2:
        raise ValueError("q must be an integer greater than or equal to 2.")
    return int(q)


def exact_tc(q, J=1.0):
    """Return the exact square-lattice transition temperature for q states and coupling J."""
    q = validate_q(q)
    if not np.isfinite(J) or J <= 0:
        raise ValueError("J must be finite and positive.")
    return float(J / np.log1p(np.sqrt(q)))


def scaling_variable(L, q, q4_log_correction=True):
    """Return the shift variable and axis label for L and q with an optional q=4 log
    correction.

    Leading shift variable x in T_peak(L) = Tc + a*x.

    q=4 uses L^(-3/2) (ln L)^(3/4); higher logarithmic terms are omitted.
    q>4 uses the asymptotic first-order volume scaling, not a critical nu.
    """
    q = validate_q(q)
    L = np.asarray(L, dtype=float)
    if np.any(~np.isfinite(L)) or np.any(L <= 1):
        raise ValueError("All values of L must be finite and greater than 1.")
    exponent = {2: 1.0, 3: 6.0 / 5.0, 4: 1.5}.get(q, 2.0)
    x = L ** (-exponent)
    label = {2: r"$1/L$", 3: r"$L^{-6/5}$", 4: r"$L^{-3/2}$"}.get(q, r"$1/L^2$")
    if q == 4 and q4_log_correction:
        x *= np.log(L) ** 0.75
        label = r"$L^{-3/2}(\ln L)^{3/4}$"
    return x, label


def get_peak_quadratic(temperature, susceptibility):
    """Return the susceptibility peak temperature and status, flagging unresolved boundary
    maxima.
    """
    data = pd.DataFrame({"T": temperature, "chi": susceptibility})
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    data = data.groupby("T", as_index=False)["chi"].mean().sort_values("T")
    T, chi = data["T"].to_numpy(), data["chi"].to_numpy()
    if len(T) < 3:
        return np.nan, "insufficient_points"
    if np.allclose(chi, chi[0], rtol=1e-12, atol=0):
        return np.nan, "flat_curve"
    i = int(np.argmax(chi))
    if i in (0, len(T) - 1):
        return float(T[i]), "boundary"
    # Center and scale T to make the local quadratic numerically stable.
    scale = T[i + 1] - T[i - 1]
    u = (T[i - 1:i + 2] - T[i]) / scale
    a, b, _ = np.polyfit(u, chi[i - 1:i + 2], 2)
    if a < 0:
        vertex = -b / (2 * a)
        if u[0] <= vertex <= u[-1]:
            return float(T[i] + vertex * scale), "quadratic"
    return float(T[i]), "grid"


def load_peak_data(data_dir, q, L_list, version_list, source="CatFlow",
                   temperature_window=None, exclude_boundary=True, **selection):
    """Read the selected Potts runs and return size-wise peak statistics and per-run
    diagnostics.

    The SEM is across versions, not across temperatures. Missing files and
    unresolved peaks are retained in the diagnostics table.
    """
    q = validate_q(q)
    if source not in ("CatFlow", "MC"):
        raise ValueError("source must be either 'CatFlow' or 'MC'.")
    if temperature_window is not None:
        low, high = temperature_window
        if not np.isfinite([low, high]).all() or low >= high:
            raise ValueError("temperature_window must be a pair (T_min, T_max) of finite temperatures with T_min < T_max.")
    file_source = "Cat" if source == "CatFlow" else "MC"
    records = []
    for L in sorted(set(L_list)):
        if isinstance(L, bool) or int(L) != L or L <= 1:
            raise ValueError("L_list must contain only integers greater than 1.")
        for version in sorted(set(version_list)):
            data, selected_path = load_observable_csv(data_dir, source, L, version, q, **selection)
            path = selected_path or Path(data_dir) / f"Potts_Data_{file_source}_Model_L{L}_different_{version}_q{q}.csv"
            record = dict(q=q, source=source, L=L, version=version,
                          Tc_peak=np.nan, status="missing_file", used=False,
                          file=str(path))
            if path.is_file():
                data = pd.read_csv(path)
                required = ["Temperature", "Susceptibility"]
                if not set(required).issubset(data.columns):
                    raise ValueError(f"{path}: Missing required column 'Temperature' or 'Susceptibility'.")
                data = data[required].apply(pd.to_numeric, errors="coerce")
                if temperature_window is not None:
                    data = data[data.Temperature.between(low, high)]
                peak, status = get_peak_quadratic(data.Temperature, data.Susceptibility)
                record.update(Tc_peak=peak, status=status,
                              used=bool(np.isfinite(peak) and
                                        (not exclude_boundary or status != "boundary")))
            records.append(record)
    diagnostics = pd.DataFrame(records, columns=[
        "q", "source", "L", "version", "Tc_peak", "status", "used", "file"])
    valid = diagnostics.loc[diagnostics.used.astype(bool)]
    stats = valid.groupby("L").Tc_peak.agg(["mean", "sem", "count"]).reset_index()
    stats.columns = ["L", "Tc_mean", "Tc_sem", "n_versions"]
    omitted = diagnostics[~diagnostics.used.astype(bool)]
    if not omitted.empty:
        counts = omitted.status.value_counts().to_dict()
        warnings.warn(f"q={q}, {source}: Excluded files or curves by reason: {counts}. See the diagnostics table for details.",
                      stacklevel=2)
    return stats, diagnostics


def fit_fss(stats, q, min_L=2, q4_log_correction=True):
    """Fit stats above the size cutoff for q and return the free Tc intercept and fit
    diagnostics.

    Unweighted OLS, matching the Ising reference; Tc is a free intercept.

    Tc_fit_se is the regression residual standard error. It does not include
    peak discretization or finite-size systematic errors.
    """
    selected = stats.loc[(stats.L >= min_L) & np.isfinite(stats.Tc_mean)].copy()
    selected = selected.sort_values("L").reset_index(drop=True)
    if selected.L.nunique() < 3:
        raise ValueError(f"q={q}: Finite-size scaling requires at least 3 distinct valid lattice sizes. Found {len(selected)}.")
    if selected.L.duplicated().any():
        raise ValueError("stats must contain exactly one row per lattice size L.")
    x, xlabel = scaling_variable(selected.L.to_numpy(), q, q4_log_correction)
    fit = linregress(x, selected.Tc_mean.to_numpy())
    return dict(q=q, stats=selected, x=x, xlabel=xlabel, Tc=float(fit.intercept),
                Tc_fit_se=float(fit.intercept_stderr), slope=float(fit.slope),
                R_squared=float(fit.rvalue ** 2), min_L=int(selected.L.min()),
                n_L=len(selected))


def plot_fss(result, source="CatFlow", train_L=32, J=1.0):
    """Plot result for source, mark train_L and the exact Tc at J, and return the figure and
    axes.
    """
    colors = dict(data_point="#3498db", data_err="#8ebbfeb0",
                  fit_line="#a6e3a1", training="red", exact="#e74c3c")
    stats, x = result["stats"], result["x"]
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.plot(x, stats.Tc_mean, "o", color=colors["data_point"], markersize=8,
            label=r"$\chi$ peaks", zorder=2)
    finite_sem = np.isfinite(stats.Tc_sem.to_numpy())
    if finite_sem.any():
        ax.errorbar(x[finite_sem], stats.Tc_mean.to_numpy()[finite_sem],
                    yerr=stats.Tc_sem.to_numpy()[finite_sem], fmt="none",
                    ecolor=colors["data_err"], elinewidth=2, capsize=3, zorder=2)
    fit_x = np.array([0.0, x.max() * 1.1])
    ax.plot(fit_x, result["Tc"] + result["slope"] * fit_x,
            color=colors["fit_line"], linewidth=2,
            label=f'Linear fit ($T_0={result["Tc"]:.4f}$)', zorder=1)
    train = np.flatnonzero(stats.L.to_numpy() == train_L)
    if len(train):
        i = train[0]
        ax.plot(x[i], stats.Tc_mean.iloc[i], "o", markerfacecolor="none",
                markeredgecolor=colors["training"], markersize=18, markeredgewidth=2,
                label=f"training L={train_L}", zorder=3)
    reference = exact_tc(result["q"], J)
    ax.plot(0, reference, "*", color=colors["exact"], markersize=12,
            label=rf"$T_c$ (Exact) $\approx$ {reference:.4f}", zorder=4)
    ax.set_ylabel(r"$T_{peak}(L)$", fontsize=20, fontweight="bold")
    ax.set_xlabel(result["xlabel"], fontsize=20, fontweight="bold")
    ax.set_title(f'{source}, q={result["q"]}', fontsize=14)
    ax.tick_params(axis="both", which="major", labelsize=14)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=12, loc="upper left", frameon=False)
    ax.set_xlim(left=-0.032 * x.max(), right=1.15 * x.max())
    fig.tight_layout()
    return fig, ax


def fit_fss_unknown(stats, min_L=2, p_bounds=(0.05, 6.0), compute_loo=True):
    """Fit the shift exponent and Tc from stats within p_bounds and return the fit and
    diagnostics.

    Fit Tc + A*(L/Lref)^(-p) without q or any exact-theory input.

    Variable projection minimizes unweighted SSE over a shared p interval.
    Conditional covariance uses the local Jacobian and n-3 residual degrees
    of freedom. Bounds and near-singular fits are flagged, not concealed.
    """
    from scipy.optimize import minimize_scalar
    from scipy.stats import t as student_t
    low, high = map(float, p_bounds)
    if not 0 < low < high: raise ValueError('Require 0 < p_low < p_high')
    selected=stats.loc[(stats.L>=min_L)&np.isfinite(stats.Tc_mean)].sort_values('L').copy()
    if selected.L.nunique()<4 or selected.L.duplicated().any():
        raise ValueError('Free Tc,A,p fit requires at least 4 distinct valid sizes')
    L=selected.L.to_numpy(float);y=selected.Tc_mean.to_numpy(float)
    ref=float(np.exp(np.mean(np.log(L))));logr=np.log(L/ref)
    def solve(p):
        """Return the residual sum of squares and linear coefficients for trial power p."""
        z=np.exp(-p*logr);X=np.column_stack([np.ones(len(L)),z])
        beta=np.linalg.lstsq(X,y,rcond=None)[0]
        residual=y-X@beta
        return float(residual@residual),beta
    grid=np.linspace(low,high,121);sse=np.array([solve(p)[0] for p in grid]);i=int(sse.argmin())
    opt=minimize_scalar(lambda p:solve(p)[0],bounds=(grid[max(0,i-1)],grid[min(len(grid)-1,i+1)]),
                        method='bounded',options={'xatol':1e-10})
    candidates=[low,high,float(opt.x)]
    p=min(candidates,key=lambda v:solve(v)[0]);rss,beta=solve(p);tc,A=beta
    z=np.exp(-p*logr);jac=np.column_stack([np.ones(len(L)),z,-A*z*logr])
    dof=len(L)-3;rank=np.linalg.matrix_rank(jac)
    condition=float(np.linalg.cond(jac))
    covariance=np.linalg.pinv(jac.T@jac)*(rss/dof)
    se=np.sqrt(np.maximum(np.diag(covariance),0)) if rank==3 else np.full(3,np.nan)
    bound=bool(min(p-low,high-p)<1e-4*(high-low))
    status='p_at_bound' if bound else ('ill_conditioned' if rank<3 or condition>1e8 else 'local_fit_only')
    width=student_t.ppf(.975,dof)*se
    # At a bound, symmetric unconstrained intervals have no valid coverage.
    ci=np.column_stack([np.array([tc,A,p])-width,np.array([tc,A,p])+width])
    if bound or rank<3:ci[:]=np.nan
    tss=float(np.sum((y-y.mean())**2))
    result=dict(stats=selected,Tc=float(tc),Tc_fit_se=float(se[0]),slope=float(A),A=float(A),
        p=float(p),p_fit_se=float(se[2]),L_ref=ref,Tc_ci_low=ci[0,0],Tc_ci_high=ci[0,1],
        p_ci_low=ci[2,0],p_ci_high=ci[2,1],dof=dof,n_L=len(L),min_L=int(L.min()),
        R_squared=1-rss/tss if tss>0 else np.nan,rmse=np.sqrt(rss/len(L)),
        condition=condition,status=status,p_bounds=(low,high),loo_rmse=np.nan)
    if compute_loo and len(L)>=5:
        errors=[]
        for j in range(len(L)):
            train=selected.drop(selected.index[j])
            hold=fit_fss_unknown(train,min_L=min_L,p_bounds=p_bounds,compute_loo=False)
            pred=hold['Tc']+hold['A']*(L[j]/hold['L_ref'])**(-hold['p'])
            errors.append(y[j]-pred)
        result['loo_rmse']=float(np.sqrt(np.mean(np.square(errors))))
    return result


def predict_fss_unknown(result, inverse_L):
    """Return predicted peak temperatures from result at the supplied inverse_L values.

    Evaluate free-p fit on common x=1/L; x=0 is fitted Tc.
    """
    x=np.asarray(inverse_L,dtype=float)
    if np.any(x<0):raise ValueError('inverse_L must be nonnegative')
    return result['Tc']+result['A']*(x*result['L_ref'])**result['p']

"""Peak-temperature differences and fixed-exponent Tc extrapolation (no Binder input)."""
from itertools import combinations
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import linregress




def peak_temperatures(raw, column, window=None):
    """Return grid and refined peak temperatures by size for raw column data within window."""
    rows = []
    if window is not None and (not np.isfinite(window).all() or window[0] >= window[1]):
        raise ValueError('Peak window must be (T_min, T_max).')
    for L, group in raw.groupby('L'):
        curve = group.groupby('Temperature')[column].mean().dropna().sort_index()
        if window is not None:
            curve = curve.loc[(curve.index >= window[0]) & (curve.index <= window[1])]
        T, y = curve.index.to_numpy(float), curve.to_numpy(float)
        peak, grid, step, status = np.nan, np.nan, np.nan, 'insufficient_or_flat'
        if len(T) >= 3 and not np.allclose(y, y[0]):
            i = int(np.argmax(y))
            grid = T[i]
            status = 'boundary_peak'
            if 0 < i < len(T)-1:
                u = T[i-1:i+2]-T[i]
                a, b, _ = np.polyfit(u, y[i-1:i+2], 2)
                step = float(np.max(np.diff(T[i-1:i+2])))
                peak, status = T[i], 'grid'
                if a < 0 and u[0] <= -b/(2*a) <= u[-1]:
                    peak, status = T[i]-b/(2*a), 'quadratic'
        rows.append(dict(L=L, T_peak=peak, T_grid_peak=grid, local_grid_step=step,
                         peak_status=status, n_versions=group.version.nunique()))
    return pd.DataFrame(rows, columns=['L', 'T_peak', 'T_grid_peak', 'local_grid_step',
                                      'peak_status', 'n_versions'])


def fit_temperature_differences(peaks, p_bounds=(0.05, 6.0)):
    """Fit pairwise differences of peaks within p_bounds and return the shift parameters and
    fit status.

    Profile amplitude using all T_i-T_j; neither exact Tc nor q is an input.

    Pair differences are correlated. Their SSE is n times the centered-temperature
    SSE, so they are not counted as independent observations for uncertainty.
    """
    valid = peaks.loc[np.isfinite(peaks.T_peak)].sort_values('L')
    result = dict(n_L=len(valid), p=np.nan, nu_shift=np.nan, amplitude=np.nan,
                  L_ref=np.nan, rmse_difference=np.nan, fit_status='insufficient_sizes')
    lo, hi = p_bounds
    if not 0 < lo < hi:
        raise ValueError('Require 0 < p_min < p_max.')
    if len(valid) < 3:
        return result
    L, T = valid.L.to_numpy(float), valid.T_peak.to_numpy(float)
    if np.ptp(T) <= 1e-8:
        result['fit_status'] = 'flat_peak_temperatures'
        return result
    i, j = np.triu_indices(len(L), 1)
    dy = T[i]-T[j]
    def profile(p):
        """Return the mean squared difference residual and fitted amplitude for trial exponent
        p.
        """
        z = (L/L.min())**(-p)
        dz = z[i]-z[j]
        amplitude = np.dot(dz, dy)/np.dot(dz, dz)
        return np.mean((dy-amplitude*dz)**2), amplitude
    # Search each local coarse-grid minimum to avoid trusting a single bracket.
    grid = np.linspace(lo, hi, 401)
    scores = np.array([profile(p)[0] for p in grid])
    candidates = [(scores[0], lo), (scores[-1], hi)]
    for k in range(1, len(grid)-1):
        if scores[k] <= scores[k-1] and scores[k] <= scores[k+1]:
            fitted = minimize_scalar(lambda p: profile(p)[0], bounds=(grid[k-1], grid[k+1]),
                                     method='bounded', options={'xatol': 1e-10})
            if fitted.success:
                candidates.append((fitted.fun, fitted.x))
    score, p = min(candidates)
    if min(p-lo, hi-p) <= 1e-5*(hi-lo):
        result['fit_status'] = 'p_at_search_bound'
        return result
    result.update(p=p, nu_shift=1/p, amplitude=profile(p)[1], L_ref=L.min(),
                  rmse_difference=np.sqrt(score), fit_status='ok')
    return result


def difference_diagnostics(peaks, p_bounds=(0.05, 6.0), tolerance=1e-8):
    """Return pairwise peak differences and three-size exponent estimates within p_bounds and
    tolerance.
    """
    valid = peaks.loc[np.isfinite(peaks.T_peak)].sort_values('L')
    pairs, triples = [], []
    for a, b in combinations(valid.itertuples(index=False), 2):
        pairs.append(dict(L1=a.L, L2=b.L, T1_minus_T2=a.T_peak-b.T_peak))
    for a, b, c in combinations(valid.itertuples(index=False), 3):
        d12, d23 = a.T_peak-b.T_peak, b.T_peak-c.T_peak
        p, status = np.nan, 'zero_or_nonmonotonic_difference'
        if min(abs(d12), abs(d23)) > tolerance and np.sign(d12) == np.sign(d23):
            A, B = np.log(b.L/a.L), np.log(c.L/b.L)
            def equation(p):
                """Return the log-ratio residual for trial power p and the current three
                lattice sizes.
                """
                return np.log(np.expm1(p*A))-np.log(-np.expm1(-p*B))-np.log(d12/d23)
            try:
                p = brentq(equation, *p_bounds)
                lo, hi = p_bounds
                status = 'ok' if min(p-lo, hi-p) > 1e-5*(hi-lo) else 'p_at_search_bound'
            except ValueError:
                status = 'no_positive_root_in_bounds'
        triples.append(dict(L1=a.L, L2=b.L, L3=c.L, p=p,
                            nu_shift=1/p if status == 'ok' else np.nan, status=status))
    return (pd.DataFrame(pairs, columns=['L1', 'L2', 'T1_minus_T2']),
            pd.DataFrame(triples, columns=['L1', 'L2', 'L3', 'p', 'nu_shift', 'status']))


def fit_tc_fixed_p(peaks, p):
    """Fit peaks at fixed p and return the bulk transition temperature and fit statistics."""
    valid = peaks.loc[np.isfinite(peaks.T_peak)].sort_values('L')
    result = dict(Tc_fit=np.nan, a=np.nan, Tc_ols_se_fixed_p=np.nan,
                  rmse_T=np.nan, fit_status='invalid_p')
    if not np.isfinite(p) or p <= 0:
        return result
    if len(valid) < 3:
        result['fit_status'] = 'insufficient_sizes'
        return result
    x, y = valid.L.to_numpy(float)**(-p), valid.T_peak.to_numpy(float)
    fit = linregress(x, y)
    result.update(Tc_fit=fit.intercept, a=fit.slope,
                  Tc_ols_se_fixed_p=fit.intercept_stderr,
                  rmse_T=np.sqrt(np.mean((y-fit.intercept-fit.slope*x)**2)), fit_status='ok')
    return result


def difference_jackknife(raw, column, peaks, window=None, p_bounds=(0.05, 6.0)):
    """Refit each leave-one-run-out sample and return the errors of nu and Tc plus fit status."""
    versions = sorted(raw.version.unique())
    grids = [set(map(tuple, raw.loc[raw.version == v, ['L', 'Temperature']].to_numpy()))
             for v in versions]
    if len(versions) < 3 or not all(g == grids[0] for g in grids):
        return np.nan, np.nan, 'need_3_complete_versions_with_same_selected_grid'
    base_sizes = set(peaks.loc[np.isfinite(peaks.T_peak), 'L'])
    values = []
    for omitted in versions:
        reduced = peak_temperatures(raw.loc[raw.version != omitted], column, window)
        if set(reduced.loc[np.isfinite(reduced.T_peak), 'L']) != base_sizes:
            return np.nan, np.nan, 'leave_one_out_sizes_changed'
        fit = fit_temperature_differences(reduced, p_bounds)
        if fit['fit_status'] != 'ok':
            return np.nan, np.nan, 'leave_one_out_'+fit['fit_status']
        tc = fit_tc_fixed_p(reduced, fit['p'])
        if tc['fit_status'] != 'ok':
            return np.nan, np.nan, 'leave_one_out_'+tc['fit_status']
        values.append([fit['nu_shift'], tc['Tc_fit']])
    values = np.asarray(values)
    se = np.sqrt((len(values)-1)/len(values)*((values-values.mean(axis=0))**2).sum(axis=0))
    return se[0], se[1], 'ok'

"""Energy-fluctuation FSS; read-only inputs, independent-run cluster bootstrap.

CSV Capacity uses torch.var correction=1 in the existing sampler. Thus the
CSV-derived variance is a sample variance, unlike population moments from NPZ.
No sample count or chain independence is inferred from a CSV filename.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.stats import chi2


def critical_temperature(q, J=1.):
    """Return the exact Potts transition temperature at coupling J for q states."""
    return J / np.log1p(np.sqrt(q))


def energy_per_spin(spins, J=1.):
    """Return the periodic Potts energy per site for each configuration in spins at coupling J."""
    s = np.asarray(spins)
    if s.ndim < 3 or s.shape[-1] != s.shape[-2]:
        raise ValueError('Expected [..., L, L] square configurations')
    return -J * ((s == np.roll(s, 1, -1)).astype(float) +
                 (s == np.roll(s, 1, -2))).mean(axis=(-2, -1))


def energy_statistics(e, L, T, ddof=0):
    """Return the mean, variance, fluctuation measure and heat capacity for energies e at L and
    T.
    """
    e = np.asarray(e, dtype=float)
    if L <= 0 or T <= 0 or not np.all(np.isfinite(e)) or e.size <= ddof:
        raise ValueError('Require finite energies, positive L,T and sufficient samples')
    var = e.var(ddof=ddof)
    C = L**2 * var / T**2
    delta = 2*np.sqrt(var)
    np.testing.assert_allclose(delta, 2*T/L*np.sqrt(C), atol=1e-14)
    return dict(mean_e=e.mean(), var_e=var, delta=delta, C=C)


def block_bootstrap_energy(chains, L, T, block_length, n_boot=1000, seed=42):
    """Resample circular blocks within chains and return the energy statistics of each draw at
    L and T.

    Circular time blocks independently within each chain. Input [chain,time].

    Caller must supply verified chain layout and compare multiple block lengths.
    This does not establish equilibrium or remove metastable trapping.
    """
    a = np.asarray(chains, dtype=float)
    if a.ndim != 2 or not 1 <= block_length <= a.shape[1]:
        raise ValueError('Require [chain,time] and valid block length')
    rng = np.random.default_rng(seed)
    nt = a.shape[1]
    values = []
    for _ in range(n_boot):
        draws = []
        for chain in a:
            starts = rng.integers(nt, size=int(np.ceil(nt/block_length)))
            idx = (starts[:, None]+np.arange(block_length)) % nt
            draws.append(chain[idx.ravel()[:nt]])
        values.append(energy_statistics(np.asarray(draws), L, T))
    return pd.DataFrame(values)




def analyze(curves, n_boot=1000, seed=42, critical_window=.12):
    """Resample complete runs in curves and return the energy fluctuation summary and bootstrap
    draws.

    Bootstrap complete independent runs, reselecting peak in every draw.

    Fixed Tc uses linear interpolation of C(T), not fabricated Tc samples.
    Versions must represent independently initialized experiments. Missing or
    single-run sizes remain visible, but cannot support an uncertainty fit.
    """
    rng = np.random.default_rng(seed)
    rows, draws = [], {}
    for (q, src, L), g in curves.groupby(['q','source','L']):
        tc = critical_temperature(q)
        runs = [d.sort_values('T') for _,d in g.groupby('run')]
        grid = runs[0]['T'].to_numpy()
        aligned = any(len(d)!=len(grid) or not np.allclose(d['T'],grid,atol=2e-7,rtol=0) for d in runs)
        common_lo = max(d['T'].min() for d in runs)
        common_hi = min(d['T'].max() for d in runs)
        grid = grid[(grid >= common_lo) & (grid <= common_hi)]
        if len(grid) < 3:
            continue
        C = np.array([np.interp(grid,d['T'],d.C) for d in runs])
        mask = abs(grid-tc) <= critical_window
        if mask.sum() < 3:
            continue
        ts = grid[mask]; cs = C[:,mask]; nr = len(runs)
        # Synchronized version resampling across temperatures in a curve.
        idx = rng.integers(nr,size=(n_boot,nr))
        boot = cs[idx].mean(axis=1)
        mean = cs.mean(axis=0)
        peak = np.argmax(boot,axis=1); ip = mean.argmax()
        for mode in ['C_peak_grid','Tc_interpolated']:
            if mode == 'C_peak_grid':
                t, c = ts[ip], mean[ip]
                tb, cb = ts[peak], boot[np.arange(n_boot),peak]
                boundary = ip in (0,len(ts)-1)
            else:
                if not grid.min() <= tc <= grid.max():
                    continue
                t = tc; c = np.interp(tc,grid,C.mean(axis=0))
                cb = np.array([np.interp(tc,grid,v) for v in C[idx].mean(axis=1)])
                tb = np.full(n_boot,tc); boundary = False
            delta = 2*t/L*np.sqrt(c); db = 2*tb/L*np.sqrt(cb)
            key = (q,src,L,mode)
            draws[key] = db if nr >= 2 else np.full(n_boot,np.nan)
            lo,hi = np.quantile(db,[.025,.975]) if nr>=2 else (np.nan,np.nan)
            rows.append(dict(q=q,source=src,L=L,mode=mode,T=t,C=c,
                             var_e=c*t*t/L**2,delta=delta,delta_lo=lo,delta_hi=hi,
                             delta_se=db.std(ddof=1) if nr>=2 else np.nan,
                             n_runs=nr,peak_boundary=boundary,
                             T_lo=np.quantile(tb,.025),T_hi=np.quantile(tb,.975),
                             Tc=tc,grid_aligned_by_interpolation=aligned,grid_spacing=np.max(np.diff(grid))))
    return pd.DataFrame(rows),draws


def design(L, model):
    """Return the design matrix for the specified finite-size model at lattice sizes L."""
    L = np.asarray(L,dtype=float)
    if model.startswith('first_'):
        omega = float(model.split('_')[1])
        return np.column_stack([np.ones(len(L)), L**(-omega)])
    if model.startswith('continuous_power_'):
        exponent = float(model.rsplit('_', 1)[1])
        return np.column_stack([L**(-exponent), L**(-exponent-1)])
    if model == 'ising_log':
        # Delta^2 L^2 = A log L + B: includes regular heat-capacity background.
        return np.column_stack([np.log(L),np.ones(len(L))])
    raise ValueError(model)


def fit_windows(summary, draws, windows=(12,16,20,24)):
    """Fit summary and draws over the requested size windows and return a table of scaling
    fits.
    """
    out = []
    for (q,src,mode),group in summary.groupby(['q','source','mode']):
        for low in windows:
            g = group[(group.L>=low)&(group.n_runs>=2)&(~group.peak_boundary)].sort_values('L')
            g = g[np.isfinite(g.delta_se)&(g.delta_se>0)]
            if len(g)<4:
                continue
            L,y,se = g.L.to_numpy(),g.delta.to_numpy(),g.delta_se.to_numpy()
            b = np.array([draws[(q,src,int(l),mode)] for l in L]).T
            continuous = 'continuous_power_0.8' if q == 3 else ('continuous_power_0.5' if q == 4 else 'ising_log')
            for model in ['first_1','first_2',continuous]:
                # ising_log for q6 is an explicit Ising-like alternative, not q6 universality.
                X = design(L,model)
                yy,ss,bb = y,se,b
                if model=='ising_log':
                    yy=y*y*L*L; ss=2*y*L*L*se; bb=b*b*L*L
                inv = np.linalg.pinv(X/ss[:,None])
                beta=inv@(yy/ss); beta_boot=(inv@(bb/ss).T).T
                residual=(yy-X@beta)/ss; chisq=float(residual@residual); dof=len(L)-2
                ci=np.quantile(beta_boot,[.025,.975],axis=0)
                out.append(dict(q=q,source=src,mode=mode,model=model,L_min=int(L.min()),
                                L_max=int(L.max()),n_sizes=len(L),p0=beta[0],p1=beta[1],
                                p0_lo=ci[0,0],p0_hi=ci[1,0],p1_lo=ci[0,1],p1_hi=ci[1,1],
                                chi2=chisq,dof=dof,reduced_chi2=chisq/dof,
                                p_value_approx=chi2.sf(chisq,dof),
                                interpretation='exploratory; no automatic order classification'))
    result = pd.DataFrame(out)
    if len(result):
        result = result.drop_duplicates(["q","source","mode","model","L_min","L_max"])
    return result


def comparison(summary, draws):
    """Return paired fluctuation differences, intervals and variance ratios from summary and
    draws.
    """
    rows=[]
    for (q,L,mode),g in summary.groupby(['q','L','mode']):
        if set(g.source)!={'Cat','MC'}:
            continue
        a=g.set_index('source'); d=draws[(q,'Cat',L,mode)]-draws[(q,'MC',L,mode)]
        valid=np.all(np.isfinite(d))
        lo,hi=np.quantile(d,[.025,.975]) if valid else (np.nan,np.nan)
        rows.append(dict(q=q,L=L,mode=mode,epsilon=a.loc['Cat','delta']-a.loc['MC','delta'],
                         epsilon_lo=lo,epsilon_hi=hi,
                         variance_ratio=a.loc['Cat','var_e']/a.loc['MC','var_e']))
    return pd.DataFrame(rows)


def direct_peak_points(scan, critical_window=.12):
    """Return the mean heat-capacity maxima on shared scan temperatures within critical_window.

    Peak mean C on temperatures shared by available runs; no interpolation.

    Combine within-run variances with equal run weights, not pooled energies.
    """
    rows=[]
    if scan.empty:return pd.DataFrame(rows)
    for (q,source,L),g in scan.groupby(['q','source','L']):
        tc=critical_temperature(q)
        runs=[d for _,d in g.groupby('run')]
        keys=set.intersection(*(set(d.T_key) for d in runs))
        valid=g[g.T_key.isin(keys)&((g['T']-tc).abs()<=critical_window)]
        if valid.empty:continue
        grouped=valid.groupby('T_key').agg(C=('C','mean'),var_e=('var_e','mean'),T=('T','mean'))
        key=grouped.C.idxmax(); peak=grouped.loc[key]
        selected=valid[valid.T_key==key]
        rows.append(dict(q=q,source=source,L=L,T=float(peak['T']),
                         sigma_e=np.sqrt(peak.var_e),var_e=peak.var_e,C=peak.C,
                         n_runs=len(runs),n_samples=int(selected.n_samples.sum()),
                         peak_boundary=key in (grouped.index.min(),grouped.index.max()),
                         origin='NPZ individual energy_per_spin; ddof=0'))
    return pd.DataFrame(rows)

"""Potts per-configuration distributions and periodic spatial correlations."""
from pathlib import Path

import numpy as np
import torch

# Local categorical FFT statistics; no dependency on Ising_model.
try:
    from .lattice_field_mcmc.matter_fields.nearest_neighbor_coupling.spin_distribution_stats import SpinDistributionStats
except ImportError:
    from lattice_field_mcmc.matter_fields.nearest_neighbor_coupling.spin_distribution_stats import SpinDistributionStats


def _legacy_distribution_path(save_dir, source, L, version, q, temperature):
    """Return the legacy distribution path for the requested source, size, version, q and
    temperature.
    """
    return Path(save_dir) / 'distributions' / (
        f'Potts_{source}_L{L}_{version}_q{q}_T{float(temperature):.9g}.npz')


def _legacy_save_distribution(spins, temperature, save_dir, source, version, q,
                            J=1.0, batch_size=64, bins=80):
    """Save distributions and correlations for spins at temperature and return the legacy
    archive path.

    Save one temperature's [samples,L,L] states, without retaining spins.

    m=(q*max_a(n_a)-1)/(q-1), e=E/L². P_m/P_e are densities.
    G(r)=(q*<delta(s_i,s_{i+r})>-1)/(q-1), averaged along x/y.
    C(r)=q/(q-1)*(<delta>-sum_a <n_a>²), global occupancy connected
    convention. Neither axial curve is a radial shell average.
    """
    if spins.ndim != 3 or spins.shape[-1] != spins.shape[-2]:
        raise ValueError('Expected [samples,L,L] square Potts configurations')
    if batch_size <= 0 or bins <= 0 or not np.isfinite(J) or J <= 0:
        raise ValueError('Require positive batch_size, bins and ferromagnetic J')
    stats = SpinDistributionStats('potts', int(spins.shape[-1]), q=q, J=J)
    for batch in spins.split(batch_size):
        stats.update(batch)
    result = stats.result(float(temperature))
    raw = (stats.corr_sum / stats.n_samples).numpy()
    G = (q*raw-1)/(q-1)
    r = result['r']
    result.update(G_2d=G, G_axis=.5*(G[0, r]+G[r, 0]),
                  connected_convention='global_occupancy',
                  correlation_convention='periodic_xy_axis_average',
                  magnetization_convention='majority_state_per_spin')
    # Fixed shared edges make CatFlow and MC histograms directly comparable.
    for key, values, edges in (
        ('m', result['magnetization_per_spin'], np.linspace(0, 1, bins+1)),
        ('e', result['energy_per_spin'], np.linspace(-2*J, 0, bins+1)),
    ):
        counts, _ = np.histogram(values, bins=edges)
        result[f'{key}_bin_edges'] = edges
        result[f'{key}_counts'] = counts
        result[f'P_{key}'] = counts/(stats.n_samples*np.diff(edges))
    output = distribution_path(save_dir, source, stats.L, version, q, temperature)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **result, temperature=float(temperature), L=stats.L,
                        q=q, J=J, source=source, version=str(version), n_samples=stats.n_samples)
    return output


def distributions_complete(save_dir, source, L, version, q, temperatures):
    """Return whether the selected Potts run has a distribution file for every requested
    temperature.
    """
    return all(distribution_path(save_dir, source, L, version, q, t).is_file()
               for t in temperatures)






def sample_moments(energy, magnetization, k):
    """Return the order-k absolute magnetization moment and its log derivative from paired
    samples.
    """
    energy = np.asarray(energy, dtype=float)
    magnetization = np.asarray(magnetization, dtype=float)
    if (energy.ndim != 1 or energy.shape != magnetization.shape or not energy.size
            or not np.isfinite(energy).all() or not np.isfinite(magnetization).all()
            or k not in (1, 2)):
        raise ValueError("Require finite paired sample vectors and k=1 or 2")
    observable = np.abs(magnetization)**k
    mean = observable.mean()
    derivative = energy.mean() - np.mean(energy * observable)/mean if mean > 0 else np.nan
    return mean, derivative


def _derivative_curves_one_q(moments):
    """Return equally weighted derivative curves and grid coverage for the runs in moments."""
    rows, inventory = [], []
    for (source, L, k), group in moments.groupby(['source', 'L', 'k']):
        runs = [frame.set_index('T').sort_index() for _, frame in group.groupby('version')]
        common = sorted(set.intersection(*(set(frame.index) for frame in runs)))
        inventory.append(dict(source=source, L=L, k=k, n_versions=len(runs), n_T_common=len(common)))
        if not common:
            continue
        values = np.array([frame.loc[common, 'moment'].to_numpy(float) for frame in runs])
        numerical = np.full_like(values, np.nan)
        if len(common) >= 3:
            for i, value in enumerate(values):
                if np.isfinite(value).all() and (value > 0).all():
                    numerical[i] = -np.asarray(common)**2 * np.gradient(np.log(value), common, edge_order=2)
        covariance = np.array([frame.loc[common, 'covariance'].to_numpy(float) for frame in runs])
        for method, derivatives in [('covariance', covariance), ('temperature_derivative', numerical)]:
            # An invalid run at a temperature keeps the averaged point invalid.
            mean = derivatives.mean(axis=0)
            for T, D in zip(common, mean):
                rows.append(dict(source=source, L=L, k=k, method=method, T=T, D=D))
    return (pd.DataFrame(rows, columns=['source', 'L', 'k', 'method', 'T', 'D']),
            pd.DataFrame(inventory, columns=['source', 'L', 'k', 'n_versions', 'n_T_common']))


def _fit_derivative_peaks_one_q(curves, window=None, min_points=5):
    """Fit derivative peaks from curves for one q and return the peak and exponent tables.

    Fit max|D_k| ~ L**(1/nu), requiring interior peaks and >=3 sizes.

    min_points is a resolution guard, not a statistical accuracy guarantee.
    Slope standard errors are conditional regression errors, not sampling errors.
    """
    if min_points < 5:
        raise ValueError("Require at least five temperature points for peak analysis")
    if window is not None and (not np.isfinite(window).all() or window[0] >= window[1]):
        raise ValueError("Require an increasing finite peak window")
    peaks, summaries = [], []
    for (source, method, k, L), group in curves.groupby(['source', 'method', 'k', 'L']):
        curve = group.sort_values('T')
        if window is not None:
            curve = curve.loc[curve['T'].between(*window)]
        curve = curve.loc[np.isfinite(curve.D)]
        T, y = curve['T'].to_numpy(float), curve.D.abs().to_numpy(float)
        status, height, temperature = 'insufficient_temperature_points', np.nan, np.nan
        if len(T) >= min_points:
            i = int(np.argmax(y))
            status = 'boundary_peak'
            if np.allclose(y, y[0]):
                status = 'flat_curve'
            elif 0 < i < len(T)-1:
                u = T[i-1:i+2] - T[i]
                a, b, c = np.polyfit(u, y[i-1:i+2], 2)
                if a < 0 and u[0] <= -b/(2*a) <= u[-1]:
                    temperature = T[i] - b/(2*a)
                    height = c - b*b/(4*a)
                    status = 'ok'
                else:
                    status = 'unresolved_peak'
        peaks.append(dict(source=source, method=method, k=k, L=L, D_peak=height,
                          T_peak=temperature, n_T=len(T), status=status))
    peak_table = pd.DataFrame(peaks, columns=['source', 'method', 'k', 'L', 'D_peak', 'T_peak', 'n_T', 'status'])
    # Always return rows for both sources and methods, including empty inputs.
    for source in ('MC', 'CatFlow'):
        for method in ('covariance', 'temperature_derivative'):
            for k in (1, 2):
                valid = peak_table.loc[(peak_table.source == source) & (peak_table.method == method)
                                       & (peak_table.k == k) & (peak_table.status == 'ok')
                                       & (peak_table.D_peak > 0)]
                result = dict(source=source, method=method, k=k, n_L=len(valid), nu=np.nan,
                              p=np.nan, intercept=np.nan, slope_se=np.nan, R2=np.nan,
                              status='insufficient_resolved_sizes')
                if len(valid) >= 3:
                    fit = linregress(np.log(valid.L), np.log(valid.D_peak))
                    result.update(p=fit.slope, intercept=fit.intercept, slope_se=fit.stderr, R2=fit.rvalue**2)
                    if np.isfinite(fit.slope) and fit.slope > 0:
                        result.update(nu=1/fit.slope, status='ok')
                    else:
                        result['status'] = 'nonpositive_slope'
                summaries.append(result)
    return peak_table, pd.DataFrame(summaries)

# Experiment identity and non-destructive storage.
from datetime import datetime, timezone
from uuid import uuid4


def _number(value):
    """Return a compact numeric label for value or an unknown label for None."""
    return 'unknown' if value is None else f'{float(value):.10g}'


def _safe_tag(value):
    """Return value as a filename tag or raise an error for unsafe characters."""
    value = str(value)
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', value) or value in ('.', '..'):
        raise ValueError('Tags must contain only letters, digits, underscore, dot or hyphen')
    return value


def dataset_directory(root, q, model_tag, train_L, training_delta_t=None, J=1.):
    """Return the dataset path under root for the given Potts model, coupling and training
    settings.
    """
    validate_q(q)
    exact_tc(q, J)
    return (Path(root) / f'square_J{_number(J)}' / f'q{q}' /
            f'delta_T_{_number(training_delta_t)}' / f'L0_{train_L if train_L is not None else "unknown"}' /
            f'model_{_safe_tag(model_tag)}')


def format_run_tag(model_tag, training_delta_t, inference_delta_t, version, train_L):
    """Return the Potts run label with the model, training size, version and both grid
    spacings.
    """
    return (f'{_safe_tag(model_tag)}_dTtrain{_number(training_delta_t)}'
            f'_dTeval{_number(inference_delta_t)}_different_{_safe_tag(version)}_TrainL{train_L}')


def diagnostic_temperature_points(low, high, q, J=1.):
    """Return low, exact critical and high temperatures for q states and coupling J."""
    tc = exact_tc(q, J)
    if not np.isfinite([low, high]).all() or not 0 < low < tc < high:
        raise ValueError('Require 0 < TL < Potts Tc < TH')
    return {'TL': float(low), 'Tc': tc, 'TH': float(high)}


def temperature_grid(low, high, step, targets=()):
    """Return a sorted float64 grid from low to high with the specified step and extra targets."""
    if not np.isfinite([low, high, step]).all() or not 0 < low < high or step <= 0:
        raise ValueError('Require positive increasing bounds and step')
    base = low + step * np.arange(int(np.floor((high-low)/step + 1e-9))+1)
    # Snap a numerically equal endpoint before adding the explicit upper bound.
    # Otherwise e.g. 1.13 + 17*0.01 and 1.30 can survive np.unique separately.
    base[np.isclose(base, high, rtol=0, atol=1e-10)] = high
    return np.unique(np.r_[base[base <= high+1e-10], high, list(targets)])


def _paired_observables(spins, q, J=1., batch_size=64):
    """Return total energy and magnetization arrays from Potts spins at q and J.

    Return float64 total H=-J sum(delta), m=(q*n_max-1)/(q-1).
    """
    validate_q(q)
    exact_tc(q, J)
    s = torch.as_tensor(spins)
    if (s.ndim != 3 or s.shape[-1] != s.shape[-2] or not s.shape[0]
            or not isinstance(batch_size, int) or batch_size <= 0):
        raise ValueError('Require nonempty [samples,L,L] states and positive batch size')
    if not torch.isfinite(s).all() or (s != s.long()).any() or (s < 0).any() or (s >= q).any():
        raise ValueError('Potts states must be integers in [0,q)')
    energies, mags = [], []
    for b in s.long().split(batch_size):
        E = -float(J)*((b == b.roll(1,-1)).double() + (b == b.roll(1,-2)).double()).sum((-2,-1))
        # Count states without constructing a q-channel one-hot image.
        occupancies = torch.stack([(b == a).double().mean((-2,-1)) for a in range(q)], -1)
        m = (q * occupancies.max(-1).values - 1.) / (q-1.)
        energies.append(E.cpu().numpy()); mags.append(m.cpu().numpy())
    return np.concatenate(energies), np.concatenate(mags)


def covariance_d2(spins, q, J=1., batch_size=64):
    """Return D2 and its energy and magnetization moments from the same Potts spins at q and J."""
    E, m = _paired_observables(spins, q, J, batch_size)
    m2 = np.mean(m*m, dtype=np.float64)
    em2 = np.mean(E*m*m, dtype=np.float64)
    emean = np.mean(E, dtype=np.float64)
    return dict(D2=emean-em2/m2 if m2 > 0 else np.nan, E_total_mean=emean,
                m2_mean=m2, E_m2_mean=em2, n_samples=len(E),
                D2_status='ok' if m2 > 0 else 'zero_m2')


def observable_row(spins, temperature, q, *, source, metadata, J=1., batch_size=64):
    """Return a row of observables and run metadata for spins at a single temperature.

    All columns describe the same ensemble; C uses correction=1, chi correction=0.
    """
    if source not in ('MC','CatFlow') or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Require MC/CatFlow and positive finite temperature')
    E, m = _paired_observables(spins, q, J, batch_size)
    L = int(spins.shape[-1]); n = len(E); m2 = np.mean(m*m); em2 = np.mean(E*m*m)
    occ_entropy = []
    for b in torch.as_tensor(spins).split(batch_size):
        occ = torch.stack([(b == a).double().mean((-2,-1)) for a in range(q)], -1)
        occ_entropy.extend((-(occ*torch.log(occ+1e-10)).sum(-1)).cpu().tolist())
    result = dict(metadata)
    result.update(Temperature=float(temperature), Energy=E.mean()/L**2,
                  Capacity=np.var(E, ddof=1)/temperature**2/L**2 if n > 1 else np.nan,
                  Magnetization=m.mean(), Susceptibility=L**2*np.var(m)/temperature,
                  Binder_Cumulant=1-np.mean(m**4)/(3*m2*m2) if m2 > 0 else np.nan,
                  entropy=np.mean(occ_entropy), D2=E.mean()-em2/m2 if m2 > 0 else np.nan,
                  E_total_mean=E.mean(), m2_mean=m2, E_m2_mean=em2, n_samples=n,
                  D2_status='ok' if m2 > 0 else 'zero_m2',
                  D2_method='covariance' if source == 'MC' else 'covariance_proxy',
                  L=L, q=q, J=J, source=source, lattice='square', boundary='periodic',
                  Hamiltonian='-J sum_<ij> delta(s_i,s_j)', energy_unit='total_H',
                  magnetization_convention='majority_state_per_spin')
    return result


def unique_output(directory, stem, suffix='.csv'):
    """Create directory if needed and return a unique output path with the given stem and
    suffix.
    """
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    return directory / f'{stem}_{stamp}_{uuid4().hex[:8]}{suffix}'


def save_observables_with_d2(frame, path, *, overwrite_existing=False):
    """Save frame to path or a separate covariance CSV if protected, and return the written
    path.
    """
    path = Path(path)
    required = {'Temperature','Energy','Capacity','Magnetization','Susceptibility',
                'D2','E_total_mean','m2_mean','E_m2_mean','n_samples','D2_status','D2_method',
                'q','L','L0','seed','run_tag','model_tag','training_delta_T','inference_delta_T','source'}
    if frame.empty or not required.issubset(frame):
        raise ValueError(f'Missing ensemble columns: {sorted(required-set(frame))}')
    if frame.Temperature.round(6).duplicated().any():
        raise ValueError('Duplicate temperatures')
    output = path
    if path.exists() and not overwrite_existing:
        root = path.parent.parent if path.parent.name == 'observables' else path.parent
        output = unique_output(root/'analysis'/'covariance', path.stem)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, mode='w' if overwrite_existing and output == path else 'x')
    return output


# Preserve old callable signatures, with explicit metadata for new archives.




def distribution_path(save_dir, source, L, version, q, temperature, *, run_tag=None):
    """Return the Potts distribution path for a run and temperature, using run_tag when
    provided.
    """
    if run_tag is None:
        return _legacy_distribution_path(save_dir, source, L, version, q, temperature)
    return Path(save_dir)/'distributions'/f'Potts_{source}_L{L}_{run_tag}_q{q}_T{float(temperature):.9g}.npz'


def save_potts_distribution(spins, temperature, save_dir, source, version, q,
                            J=1., batch_size=64, bins=80, *, metadata=None, overwrite_existing=False):
    """Save Potts distributions and metadata for spins at temperature and return the archive
    path.
    """
    metadata = dict(metadata or {})
    output = distribution_path(save_dir, source, int(spins.shape[-1]), version, q, temperature,
                               run_tag=metadata.get('run_tag'))
    if output.exists() and not overwrite_existing:
        # Preserve a newly sampled ensemble independently of any old NPZ.
        output = unique_output(output.parent, output.stem, '.npz')
    # Use the original histogram implementation inside an isolated temporary directory.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        original = _legacy_save_distribution(spins, temperature, tmp, source, version, q, J, batch_size, bins)
        with np.load(original, allow_pickle=False) as data:
            arrays = {key:data[key] for key in data.files}
    arrays.update({key:('unknown' if val is None else val) for key,val in metadata.items()})
    arrays.update(q=q, L=int(spins.shape[-1]), J=J, source=source, version=str(version),
                  temperature=float(temperature), lattice='square', boundary='periodic',
                  energy_total=np.asarray(arrays['energy_per_spin'], dtype=np.float64)*spins.shape[-1]**2)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('wb' if overwrite_existing else 'xb') as stream:
        np.savez_compressed(stream, **arrays)
    return output


def _check_frame(frame, path, expected):
    """Check frame against expected metadata and temperature constraints, citing path on
    failure.
    """
    for key,value in expected.items():
        if key not in frame:
            raise ValueError(f'Missing {key} in {path}')
        if value is None:
            valid = frame[key].isna() | frame[key].astype(str).eq('unknown')
        elif isinstance(value,(int,float,np.integer,np.floating)):
            valid = np.isclose(pd.to_numeric(frame[key],errors='coerce'), value, rtol=1e-8, atol=1e-10)
        else:
            valid = frame[key].astype(str).eq(str(value))
        if not np.all(valid):
            raise ValueError(f'Incompatible {key} in {path}')
    if ('Temperature' not in frame or frame.empty or not np.isfinite(frame.Temperature).all()
            or (frame.Temperature <= 0).any() or frame.Temperature.round(6).duplicated().any()):
        raise ValueError(f'Invalid temperature grid: {path}')


def load_observable_csv(data_dir, source, L, version, q, model_tag='v1', train_L=32,
                        training_delta_t=None, inference_delta_t=None, J=1., allow_legacy=True, _file_index=None):
    """Return the matching Potts observables and CSV path or (None, None) when no file matches.

    Exact new identity first, newest filename timestamp; optional unverified legacy fallback.
    """
    root = Path(data_dir)
    tag = format_run_tag(model_tag, training_delta_t, inference_delta_t, version, train_L)
    paired=load_batch_results(root,q,L,version,model_tag=model_tag,train_L=train_L,
                              training_delta_t=training_delta_t,inference_delta_t=inference_delta_t,J=J,_file_index=_file_index)
    if paired is not None:
        key='cat_observables_path' if source=='CatFlow' else 'mc_observables_path'
        if paired.get(key) and pd.notna(paired[key]):
            path=Path(paired[key]);frame=pd.read_csv(path)
            _check_frame(frame,path,dict(q=q,L=L,L0=train_L,source=source,model_tag=model_tag,
                         run_tag=tag,J=J,lattice='square',boundary='periodic',
                         training_delta_T=training_delta_t,inference_delta_T=inference_delta_t))
            return frame,path
    prefix = 'Cat' if source == 'CatFlow' else 'MC'
    stem = f'Potts_Data_{prefix}_Model_L{L}_{tag}_q{q}'
    paths = list(root.rglob('*.csv')) if _file_index is None else _file_index
    paths = [p for p in paths if _storage_physics_match(p, J)]
    candidates = sorted((p for p in paths if p.name.startswith(stem+'_') and p.suffix=='.csv'), key=lambda p:p.name, reverse=True)
    candidates += sorted(p for p in paths if p.name==stem+'.csv')
    expected = dict(q=q,L=L,L0=train_L,source=source,model_tag=model_tag,run_tag=tag,J=J,
                    lattice='square',boundary='periodic',training_delta_T=training_delta_t,
                    inference_delta_T=inference_delta_t)
    for path in candidates:
        frame = pd.read_csv(path)
        if 'batch_id' in frame:
            continue  # Paired products are eligible only through their completed manifest.
        _check_frame(frame,path,expected)
        return frame,path
    if allow_legacy and J == 1:
        legacy = f'Potts_Data_{prefix}_Model_L{L}_different_{version}_q{q}.csv'
        paths = sorted(p for p in paths if p.name==legacy)
        if len(paths) > 1:
            raise ValueError(f'Ambiguous legacy experiment: {paths}')
        if paths:
            frame = pd.read_csv(paths[0]); _check_frame(frame,paths[0],{})
            return frame,paths[0]
    return None,None


def load_moments(data_dir, q, sizes, versions=None, ks=(1,2), *, model_tag='v1', train_L=32,
                 training_delta_t=None, inference_delta_t=None, J=1., allow_legacy=True):
    """Return moment and derivative rows for q, the orders in ks and the selected sizes and
    versions.

    k=2 CSV takes precedence for the whole run. Never stitch new/old ensembles.
    """
    validate_q(q)
    root = Path(data_dir); rows=[]
    file_index = [p for p in list(root.rglob('*.csv'))+list(root.rglob('*.npz')) if _storage_physics_match(p,J)]
    if versions is None:
        versions = sorted({int(m.group(1)) for p in file_index
                           if p.suffix in ('.csv','.npz') and (m:=re.search(r'_different_(\d+)_',p.name))})
    for source in ('MC','CatFlow'):
        for L in sizes:
            for version in versions:
                frame,path = load_observable_csv(root,source,L,version,q,model_tag,train_L,
                                                training_delta_t,inference_delta_t,J,allow_legacy,_file_index=file_index)
                csv_d2 = frame is not None and 'D2' in frame and 2 in ks
                if csv_d2:
                    for r in frame.to_dict('records'):
                        rows.append(dict(source=source,q=q,L=L,version=version,T=round(float(r['Temperature']),6),
                                         k=2,moment=float(r.get('m2_mean',np.nan)),
                                         covariance=float(r['D2']) if r.get('D2_status')=='ok' else np.nan,
                                         input_path=str(path.resolve()),input_format='D2_csv'))
                tag = format_run_tag(model_tag,training_delta_t,inference_delta_t,version,train_L)
                prefix=f'Potts_{source}_L{L}_{tag}_q{q}_T'
                paths = sorted(p for p in file_index if p.suffix=='.npz' and p.name.startswith(prefix))
                new = bool(paths)
                if not paths and allow_legacy and J == 1:
                    prefix=f'Potts_{source}_L{L}_different_{version}_q{q}_T'
                    paths = sorted(p for p in file_index if p.suffix=='.npz' and p.name.startswith(prefix))
                seen=set()
                # Timestamped NPZ regeneration is a separate ensemble: newest per T.
                for archive in sorted(paths,key=lambda p:p.name,reverse=True):
                    with np.load(archive,allow_pickle=False) as d:
                        if int(d['q'])!=q or int(d['L'])!=L or not np.isclose(float(d['J']),J):
                            raise ValueError(f'Incompatible Potts archive: {archive}')
                        if new:
                            for key,val in dict(model_tag=model_tag,L0=train_L,run_tag=tag,
                                                source=source,lattice='square',boundary='periodic',
                                                training_delta_T=training_delta_t,
                                                inference_delta_T=inference_delta_t).items():
                                if key not in d:
                                    raise ValueError(f'Missing {key}: {archive}')
                                actual=d[key].item()
                                match=(str(actual)=='unknown' if val is None else
                                       np.isclose(float(actual),val,rtol=1e-8,atol=1e-10)
                                       if isinstance(val,(int,float)) else str(actual)==str(val))
                                if not match:raise ValueError(f'Incompatible {key}: {archive}')
                        if 'batch_id' in d and (frame is None or 'batch_id' not in frame):continue
                        if frame is not None and 'batch_id' in frame:
                            if 'batch_id' not in d or str(d['batch_id'])!=str(frame.batch_id.iloc[0]):continue
                        T=round(float(d['temperature']),6)
                        if T in seen:continue
                        seen.add(T)
                        E=np.asarray(d['energy_total'] if 'energy_total' in d else d['energy_per_spin']*L**2,dtype=np.float64)
                        m=np.asarray(d['magnetization_per_spin'],dtype=np.float64)
                        for k in ks:
                            if k==2 and csv_d2:continue
                            mean,D=sample_moments(E,m,k)
                            rows.append(dict(source=source,q=q,L=L,version=version,T=T,k=k,moment=mean,
                                             covariance=D,input_path=str(archive.resolve()),input_format='NPZ'))
    return pd.DataFrame(rows,columns=['source','q','L','version','T','k','moment','covariance','input_path','input_format'])






def derivative_curves(moments):
    """Return derivative curves and coverage from moments, keeping each q separate."""
    curves, inventories = [], []
    for q, group in moments.groupby('q'):
        c,i = _derivative_curves_one_q(group)
        curves.append(c.assign(q=q)); inventories.append(i.assign(q=q))
    return (pd.concat(curves,ignore_index=True) if curves else pd.DataFrame(columns=['q','source','L','k','method','T','D']),
            pd.concat(inventories,ignore_index=True) if inventories else pd.DataFrame(columns=['q','source','L','k','n_versions','n_T_common']))


def fit_derivative_peaks(curves, window=None, min_points=5):
    """Fit peaks in curves separately by q and return peak and scaling tables for the selected
    window.
    """
    peaks, summaries=[],[]
    if min_points < 5:
        raise ValueError('Require at least five temperature points')
    if curves.empty:
        p,s = _fit_derivative_peaks_one_q(curves,window,min_points)
        s = s.assign(q=np.nan,nu_theory=np.nan,absolute_error=np.nan,relative_error_pct=np.nan,interpretation='missing_data')
        return p.assign(q=np.nan),s
    for q, group in curves.groupby('q'):
        p,s = _fit_derivative_peaks_one_q(group,window,min_points)
        theory={2:1.,3:5/6,4:2/3}.get(q,np.nan)
        s=s.assign(q=q,nu_theory=theory)
        s['absolute_error']=abs(s.nu-theory)
        s['relative_error_pct']=100*s.absolute_error/theory
        s['interpretation']='continuous_nu' if q<=4 else 'effective_scaling_exponent'
        s['D2_method']=np.where(s.source=='MC','covariance','covariance_proxy')
        peaks.append(p.assign(q=q));summaries.append(s)
    return (pd.concat(peaks,ignore_index=True) if peaks else pd.DataFrame(),
            pd.concat(summaries,ignore_index=True) if summaries else pd.DataFrame())


def export_derivative_analysis(moments, output_dir, window=None):
    """Export derivative analysis of moments to output_dir and return curves, peaks and fits."""
    output = Path(output_dir);output.mkdir(parents=True,exist_ok=False)
    curves,inventory = derivative_curves(moments)
    peaks,fits = fit_derivative_peaks(curves,window)
    for name,table in [('moments',moments),('curves',curves),('inventory',inventory),('peaks',peaks),('fits',fits),
                       ('inputs',moments[['q','source','L','version','input_path','input_format']].drop_duplicates())]:
        table.to_csv(output/(name+'.csv'),index=False)
    return curves,peaks,fits


def load_selected_curves(data_dir, qs, sizes, versions=None, **selection):
    """Return selected observable curves and their file inventory for qs, sizes and versions."""
    file_index = list(Path(data_dir).rglob('*.csv'))
    if versions is None:
        versions = sorted({int(m.group(1)) for p in file_index
                           if (m:=re.search(r'_different_(\d+)_',p.name))})
    frames,inputs=[],[]
    for q in qs:
        for source in ('MC','CatFlow'):
            for L in sizes:
                for version in versions:
                    df,path=load_observable_csv(data_dir,source,L,version,q,_file_index=file_index,**selection)
                    if df is None:continue
                    frames.append(df.assign(q=q,L=L,version=version,source=source))
                    inputs.append(dict(q=q,L=L,version=version,source=source,path=str(path.resolve()),
                                       n_T=len(df),T_min=df.Temperature.min(),T_max=df.Temperature.max(),
                                       provenance='recorded' if 'run_tag' in df else 'legacy_unverified'))
    columns=['q','L','version','source','path','n_T','T_min','T_max','provenance']
    return (pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=['q','L','version','source','Temperature']),
            pd.DataFrame(inputs,columns=columns))


def load_curves(data_dir, qs=(2,6), sizes=(12,16,20,24,28,32), **selection):
    """Return heat-capacity curves and the input file inventory for the selected qs and sizes."""
    raw,inventory=load_selected_curves(data_dir,qs,sizes,**selection)
    if raw.empty:raise ValueError('No matching observable CSV curves')
    raw=raw.rename(columns={'Temperature':'T','Capacity':'C','version':'run'})
    raw['source']=raw.source.replace({'CatFlow':'Cat'})
    inventory=inventory.rename(columns={'version':'run'})
    inventory['source']=inventory.source.replace({'CatFlow':'Cat'})
    return raw[['source','q','L','run','T','C']],inventory


def load_peak_shift_data(directory, qs, sizes, versions=None, **selection):
    """Return the selected peak-shift observations and file inventory from directory."""
    raw,inventory=load_selected_curves(directory,qs,sizes,versions,**selection)
    return raw,inventory


def _distribution_candidates(save_dir, source, L, version, q):
    """Return matching distribution archive paths in reverse filename order for a Potts run."""
    prefix=f'Potts_{source}_L{L}_{version}_q{q}_T'
    return sorted(Path(save_dir).rglob(prefix+'*.npz'),key=lambda p:p.name,reverse=True)


def plot_potts_distributions(save_dir, L, version, q, temperature, *, mc_temperature=None, save_path=None):
    """Compare saved CatFlow and MC distributions at the requested temperatures and return the
    figure.
    """
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(18,5))
    for source,color in [('CatFlow','orange'),('MC','blue')]:
        target=mc_temperature if source=='MC' and mc_temperature is not None else temperature
        found=None
        for path in _distribution_candidates(save_dir,source,L,version,q):
            with np.load(path,allow_pickle=False) as d:
                if np.isclose(float(d['temperature']),target,rtol=0,atol=2e-7):
                    found={k:d[k] for k in ['m_bin_edges','e_bin_edges','P_m','P_e','r','C_axis','q','L']}
                    break
        if found is None:
            plt.close(fig)
            raise FileNotFoundError(f'Missing {source} q={q}, L={L}, T={target}, version={version}')
        if int(found['q'])!=q or int(found['L'])!=L:raise ValueError('Distribution identity mismatch')
        for ax,key in zip(axes[:2],['m','e']):
            ax.stairs(found['P_'+key],found[key+'_bin_edges'],color=color,label=source)
        axes[2].plot(found['r'],found['C_axis'],color=color,label=source)
    for ax,label in zip(axes,['m','e=E/L²','r']):
        ax.set_xlabel(label);ax.legend();ax.grid(alpha=.2)
    axes[0].set_ylabel('P(m)');axes[1].set_ylabel('P(e)');axes[2].set_ylabel('C(r)')
    fig.suptitle(f'Potts q={q}, L={L}, T={temperature:.7g}, {version}');fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True,exist_ok=True);fig.savefig(save_path,dpi=300)
    plt.show()
    return fig


def plot_saved_potts_distributions(save_dir, L, version, q, temperatures=None, figure_dir=None):
    """Return figures for the matched temperatures of a Potts run and optionally save them in
    figure_dir.
    """
    grids={}
    for source in ('MC','CatFlow'):
        values=[]
        for path in _distribution_candidates(save_dir,source,L,version,q):
            with np.load(path,allow_pickle=False) as d:values.append(float(d['temperature']))
        grids[source]=np.unique(values)
        if not values:
            print(f'Missing {source} distributions q={q}, L={L}, {version}')
            return []
    targets=[grids['CatFlow'].min(),exact_tc(q),grids['CatFlow'].max()] if temperatures is None else temperatures
    figures=[];seen=set()
    for target in targets:
        cat=float(grids['CatFlow'][np.argmin(abs(grids['CatFlow']-target))])
        mc=float(grids['MC'][np.argmin(abs(grids['MC']-cat))])
        if cat in seen or not np.isclose(cat,mc,rtol=0,atol=2e-7):continue
        seen.add(cat)
        output=Path(figure_dir)/f'Potts_distributions_L{L}_{version}_q{q}_T{cat:.9g}.png' if figure_dir else None
        figures.append(plot_potts_distributions(save_dir,L,version,q,cat,mc_temperature=mc,save_path=output))
    return figures


def _storage_physics_match(path, J):
    """Return whether the coupling recorded in path, if present, agrees with J."""
    for part in path.parts:
        if part.startswith('square_J'):
            try:return np.isclose(float(part[len('square_J'):]),J,rtol=1e-10,atol=0)
            except ValueError:return False
    return True


def direct_energy_scan(data_dir, qs=(3,6), sizes=(12,16,20,24,28,32), versions=None, **selection):
    """Read the selected archives and return energy statistics and source paths by run and
    temperature.

    Read selected archives, with one newest file per run/T and q kept separate.
    """
    rows=[];root=Path(data_dir);files=list(root.rglob('Potts_*.npz'))
    versions=versions or sorted({int(m.group(1)) for p in files
                                if (m:=re.search(r'_different_(\d+)_',p.name))})
    J=selection.get('J',1.);model=selection.get('model_tag','v1');L0=selection.get('train_L',32)
    train_dt=selection.get('training_delta_t');eval_dt=selection.get('inference_delta_t')
    for q in qs:
        for source in ('MC','CatFlow'):
            for L in sizes:
                for version in versions:
                    tag=format_run_tag(model,train_dt,eval_dt,version,L0)
                    prefix=f'Potts_{source}_L{L}_{tag}_q{q}_T'
                    chosen=[p for p in files if p.name.startswith(prefix) and _storage_physics_match(p,J)]
                    if not chosen and selection.get('allow_legacy',True) and J==1:
                        prefix=f'Potts_{source}_L{L}_different_{version}_q{q}_T'
                        chosen=[p for p in files if p.name.startswith(prefix)]
                    seen=set()
                    for p in sorted(chosen,key=lambda p:p.name,reverse=True):
                        with np.load(p,allow_pickle=False) as d:
                            if int(d['q'])!=q or int(d['L'])!=L or not np.isclose(float(d['J']),J):
                                raise ValueError(f'Incompatible metadata: {p}')
                            T=float(d['temperature']);key=round(T,6)
                            if key in seen:continue
                            seen.add(key)
                            e=np.asarray(d['energy_per_spin'],dtype=float)
                            st=energy_statistics(e,L,T)
                            rows.append(dict(q=q,source=source,L=L,run=version,T=T,T_key=key,
                                             n_samples=len(e),mean_e=st['mean_e'],var_e=st['var_e'],
                                             sigma_e=np.sqrt(st['var_e']),C=st['C'],path=str(p.resolve())))
    return pd.DataFrame(rows,columns=['q','source','L','run','T','T_key','n_samples','mean_e','var_e','sigma_e','C','path'])


def collect_potts_jsd_samples(spins, q, J=1.):
    """Return discrete energy and majority-count labels for Potts spins at q and J.

    Exact discrete labels for total H=-J*bonds and majority-state m.

    Nmax maps bijectively to m=(q*Nmax/L²-1)/(q-1) for fixed q,L.
    No float rounding or binning is involved in the empirical PMFs.
    """
    _paired_observables(spins,q,J)
    s=torch.as_tensor(spins).long()
    bonds=((s==s.roll(1,-1)).long()+(s==s.roll(1,-2)).long()).sum((-2,-1))
    counts=torch.stack([(s==a).sum((-2,-1)) for a in range(q)],-1)
    return dict(energy_label=(-bonds).cpu().numpy(),
                magnetization_label=counts.max(-1).values.cpu().numpy(),
                q=q,L=int(s.shape[-1]),J=float(J))


def discrete_jsd(a, b):
    """Return the Jensen-Shannon divergence in nats of discrete samples a and b."""
    a,b=np.asarray(a),np.asarray(b)
    if (a.ndim!=1 or b.ndim!=1 or not len(a) or not len(b)
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError('Require nonempty finite sample vectors')
    support=np.union1d(a,b)
    p=np.bincount(np.searchsorted(support,a),minlength=len(support))/len(a)
    r=np.bincount(np.searchsorted(support,b),minlength=len(support))/len(b)
    mean=(p+r)/2
    return float(.5*(np.sum(p[p>0]*np.log(p[p>0]/mean[p>0]))+
                     np.sum(r[r>0]*np.log(r[r>0]/mean[r>0]))))


def compare_potts_jsd(cat, mc):
    """Return energy and magnetization divergences from the paired label sets cat and mc."""
    for key in ['q','L','J']:
        if cat[key]!=mc[key]:raise ValueError(f'JSD {key} mismatch')
    return dict(JSD_E=discrete_jsd(cat['energy_label'],mc['energy_label']),
                JSD_M=discrete_jsd(cat['magnetization_label'],mc['magnetization_label']),
                n_cat=len(cat['energy_label']),n_mc=len(mc['energy_label']),
                jsd_method='empirical_discrete_union',log_base='e',
                energy_representation='total_H=-J*bond_matches',
                magnetization_representation='Nmax; m=(q*Nmax/L^2-1)/(q-1)')


def load_batch_results(data_dir, q, L, version, *, model_tag='v1', train_L=32,
                       training_delta_t=None,inference_delta_t=None,J=1.,**unused):
    """Return the complete batch record matching the requested Potts run settings or None.

    Select a complete paired batch; never assemble independent latest products.
    """
    tag=format_run_tag(model_tag,training_delta_t,inference_delta_t,version,train_L)
    files=unused.get('_file_index')
    if files is None:files=Path(data_dir).rglob('Potts_Batch_*_*.csv')
    candidates=sorted((p for p in files if p.name.startswith('Potts_Batch_')),key=lambda p:p.name,reverse=True)
    expected=dict(q=q,L=L,L0=train_L,model_tag=model_tag,run_tag=tag,J=J,
                  training_delta_T=training_delta_t,inference_delta_T=inference_delta_t)
    for path in candidates:
        frame=pd.read_csv(path)
        if not {'batch_id','run_tag','complete'}.issubset(frame):continue
        matches=frame[(frame.q==q)&(frame.L==L)&(frame.run_tag==tag)]
        if matches.empty:continue
        for record in matches.to_dict('records'):
            good=True
            for key,value in expected.items():
                actual=record.get(key)
                if value is None:ok=pd.isna(actual) or str(actual)=='unknown'
                elif isinstance(value,(int,float)):ok=np.isclose(float(actual),value,rtol=1e-8,atol=1e-10)
                else:ok=str(actual)==str(value)
                good=good and bool(ok)
            if not good or str(record['complete']).lower()!='true':continue
            outputs=['cat_observables_path','mc_observables_path','jsd_path',
                     'cat_diagnostic_temperatures_path','mc_diagnostic_temperatures_path']
            if any(pd.notna(record.get(k)) and str(record.get(k)) and not Path(str(record[k])).is_file()
                   for k in outputs):continue
            if 'n_temperatures' in record:
                expected_count=int(record['n_temperatures'])
                for key in ['cat_observables_path','mc_observables_path','jsd_path']:
                    product=record.get(key)
                    if pd.isna(product) or not product:continue
                    table=pd.read_csv(product)
                    if len(table)!=expected_count or 'Temperature' not in table or table.Temperature.duplicated().any():
                        good=False;break
                    # Fresh products must retain the exact completed batch identity.
                    source='CatFlow' if key.startswith('cat_') else 'MC'
                    fresh=key=='jsd_path' or source in str(record.get('sources_regenerated',''))
                    if fresh and ('batch_id' not in table or not table.batch_id.eq(record['batch_id']).all()):
                        good=False;break
                if not good:continue
            record['batch_manifest_path']=str(path.resolve())
            return record
    return None


def read_batch_jsd(record):
    """Validate and return the paired divergence table referenced by record."""
    path=record.get('jsd_path')
    if not path or pd.isna(path):raise FileNotFoundError('Selected batch has no JSD curve')
    frame=pd.read_csv(path)
    for key in ['batch_id','q','L','L0','run_tag','model_tag','J']:
        if key not in frame or not _batch_column_matches(frame[key],record[key]):
            raise ValueError(f'JSD batch identity mismatch: {key}')
    if frame.Temperature.duplicated().any():raise ValueError('Duplicate JSD temperature')
    return frame


def read_diagnostic_manifest(record, source):
    """Return the validated diagnostic manifest for source in the batch record."""
    key='cat_diagnostic_temperatures_path' if source=='CatFlow' else 'mc_diagnostic_temperatures_path'
    path=record.get(key)
    if not path or pd.isna(path):raise FileNotFoundError('Selected batch has no peak diagnostics')
    frame=pd.read_csv(path)
    if set(frame.phase)!={'TL','Tc_exact','Tchi_peak','TH'}:
        raise ValueError('Expected four diagnostic labels')
    for name in ['batch_id','q','L','run_tag']:
        if not _batch_column_matches(frame[name],record[name]):raise ValueError(f'Diagnostic {name} mismatch')
    if not frame.source.eq(source).all():raise ValueError('Diagnostic source mismatch')
    return frame


def plot_batch_diagnostics(record):
    """Return a figure comparing the four diagnostic temperatures for each source in record.

    Four labels per source; each source's peak is plotted at its own temperature.
    """
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,3,figsize=(14,16),squeeze=False)
    for source in ['MC','CatFlow']:
        table=read_diagnostic_manifest(record,source).set_index('phase')
        for i,phase in enumerate(['TL','Tc_exact','Tchi_peak','TH']):
            row=table.loc[phase]
            if pd.isna(row.distribution_path):continue
            with np.load(row.distribution_path,allow_pickle=False) as d:
                if int(d['q'])!=int(record['q']) or str(d['batch_id'])!=str(record['batch_id']):
                    raise ValueError('Archive batch identity mismatch')
                label=f'{source} T={float(d["temperature"]):.7g}'
                axes[i,0].stairs(d['P_m'],d['m_bin_edges'],label=label)
                axes[i,1].stairs(d['P_e'],d['e_bin_edges'],label=label)
                axes[i,2].plot(d['r'],d['C_axis'],label=label)
            axes[i,0].set_ylabel(phase)
    for row in axes:
        for ax in row:ax.legend(fontsize=8)
    for ax,title in zip(axes[0],['P(m)','P(e)','C(r)']):ax.set_title(title)
    fig.suptitle('Tchi_peak: source-specific grid maxima; not a same-temperature JSD pair')
    fig.tight_layout()
    return fig


def _batch_column_matches(column, value):
    """Return whether all entries in column match the expected value."""
    if isinstance(value,(int,float,np.integer,np.floating)):
        return bool(np.all(np.isclose(pd.to_numeric(column,errors='coerce'),value,rtol=1e-8,atol=1e-10)))
    return bool(column.astype(str).eq(str(value)).all())
