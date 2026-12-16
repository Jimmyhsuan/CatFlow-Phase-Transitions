"""Single-L effective exponents from existing, explicitly selected Ising cohorts.

CSV susceptibility is deliberately NOT used: the legacy column subtracts <|m|>².
Bootstrap units are entire repeat curves, preserving temperature/r covariance.
No configuration independence, autocorrelation correction or thermodynamic limit
is inferred from these repeat-conditional intervals.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress

if __package__:
    from .critical_observables import load_critical_versions, xi_from_structure
    from .analysis_functions import load_observable_csv, format_run_tag, read_archive
    from .lattice_field_mcmc.matter_fields.nearest_neighbor_coupling.spin_distribution_stats import compute_ising_thermodynamics
else:
    from critical_observables import load_critical_versions, xi_from_structure
    from analysis_functions import load_observable_csv, format_run_tag, read_archive
    from lattice_field_mcmc.matter_fields.nearest_neighbor_coupling.spin_distribution_stats import compute_ising_thermodynamics

TC = 2 / np.log(1 + np.sqrt(2))
SOURCES = ('MC', 'CatFlow')
COLORS = {'MC': 'blue', 'CatFlow': 'orange'}
MARKERS = {'MC': 'x', 'CatFlow': 'o'}


def second_moment_xi(correlation):
    """Return the second-moment length of a periodic correlation map or NaN for invalid Fourier
    modes.

    Periodic square lattice: sqrt(S(0)/S(kmin)-1)/(2 sin(pi/L)).

    Average the two smallest axial Fourier modes. Negative/zero modes or a
    negative radicand remain NaN; never abs/clip them to create a length.
    """
    c = np.asarray(correlation, dtype=float)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or not np.isfinite(c).all():
        return np.nan
    spectrum = np.fft.fft2(c).real
    s0 = spectrum[0, 0]
    sk = np.mean([spectrum[1, 0], spectrum[-1, 0], spectrum[0, 1], spectrum[0, -1]])
    if s0 <= 0 or sk <= 0 or s0 <= sk:
        return np.nan
    return np.sqrt(s0 / sk - 1) / (2 * np.sin(np.pi / len(c)))


def load_fixed_l(data_dir, *, L, train_L, versions, model_tag,
                 training_delta_T, inference_delta_T):
    """Return fixed-size observations and their file inventory for the requested runs and
    spacings.

    Keep CSV and archive ensembles separate; no replacement by nearby cohorts.

    Distribution archives have priority over duplicate compact E/M archives.
    Each archive's full run identity is checked, in addition to the filename.
    """
    if (Path(data_dir) / 'analysis' / 'critical_samples').is_dir():
        return load_critical_versions(data_dir,
            L=L, train_L=train_L, versions=versions, model_tag=model_tag,
            training_delta_T=training_delta_T, inference_delta_T=inference_delta_T)
    rows, inventory = [], []
    root = Path(data_dir)
    for source in SOURCES:
        prefix = 'MC' if source == 'MC' else 'Cat'
        for version in versions:
            frame, path = load_observable_csv(root, source, L, version, model_tag,
                None, train_L, training_delta_T, inference_delta_T)
            if frame is not None:
                for rec in frame.to_dict('records'):
                    rows.append(dict(source=source, version=version,
                        T=round(float(rec['Temperature']), 6), channel='csv',
                        mabs=float(rec['Magnetization']), cv=float(rec['Capacity']),
                        chi=np.nan, xi=np.nan, C=None, input_path=str(path)))
                inventory.append(dict(source=source, version=version, format='csv',
                    n_T=len(frame), Tmin=frame.Temperature.min(), Tmax=frame.Temperature.max(),
                    input_path=str(path), status='chi_abs_column_not_used'))
            tag = format_run_tag(model_tag, training_delta_T, inference_delta_T, version, train_L)
            seen = set()
            for folder in ('distributions', 'jsd_samples'):
                paths = sorted((root / folder).glob(f'Ising_{prefix}_L{L}_{tag}_T*.npz'))
                for path in paths:
                    a = read_archive(path)
                    T = round(a['temperature'], 6)
                    if T in seen:
                        continue
                    with np.load(path, allow_pickle=False) as z:
                        expected = dict(L=L, L0=train_L, J=1., model_tag=model_tag,
                            run_tag=tag, training_delta_T=training_delta_T,
                            inference_delta_T=inference_delta_T, source=prefix)
                        for key, value in expected.items():
                            if key not in z:
                                raise ValueError(f'Missing identity {key}: {path}')
                            actual = z[key].item()
                            matches = (np.isclose(actual, value) if isinstance(value, (int, float))
                                       else actual == value)
                            if not matches:
                                raise ValueError(f'Incompatible {key}: {path}')
                        C = np.asarray(z['C_2d'], float) if 'C_2d' in z else None
                        if C is not None:
                            if str(z['connected_convention']) != 'site_mean' or C.shape != (L, L):
                                raise ValueError(f'Incompatible connected correlation: {path}')
                            if not np.isfinite(C).all():
                                raise ValueError(f'Nonfinite C: {path}')
                    obs = compute_ising_thermodynamics(a['energy_total']/L**2,
                        a['magnetization_total']/L**2, L, a['temperature'])
                    if C is not None and not np.isclose(C.sum()/a['temperature'],
                            obs['chi_connected'], rtol=1e-4, atol=2e-4):
                        raise ValueError(f'Correlation / susceptibility sum rule failed: {path}')
                    rows.append(dict(source=source, version=version, T=T,
                        channel='archive', mabs=obs['mean_abs_magnetization'],
                        cv=obs['specific_heat_per_spin'], chi=obs['chi_connected'],
                        xi=second_moment_xi(C) if C is not None else np.nan,
                        C=C, input_path=str(path)))
                    inventory.append(dict(source=source, version=version, format=folder,
                        n_T=1, Tmin=T, Tmax=T, input_path=str(path),
                        n_samples=len(a['energy_total']), seed=a['seed'],
                        status='ok' if C is not None else 'no_spatial_samples'))
                    seen.add(T)
    columns = ['source', 'version', 'T', 'channel', 'mabs', 'cv', 'chi', 'xi', 'C', 'input_path']
    return pd.DataFrame(rows, columns=columns), pd.DataFrame(inventory)


def prepare_curves(raw, L, n_boot=1000, seed=20261108, tc_atol=1e-6):
    """Resample complete paired runs in raw and return curves and a coverage table for size L.

    Complete paired repeat matrices; resample whole repeats, not T or r.

    For xi, the nonlinear ratio is recomputed from each resampled mean connected
    structure factor. This is equivalent to FFT of the resampled mean C for old
    archives. Compact critical archives use the same within-repeat estimator.
    """
    if n_boot < 100:
        raise ValueError('Use at least 100 bootstrap replicates')
    rng = np.random.default_rng(seed)
    curves, coverage = {}, []
    for name, field, channel in [('beta', 'mabs', 'csv'), ('gamma', 'chi', 'archive'),
                                  ('nu', 'xi', 'archive'), ('cv_minus', 'cv', 'csv'),
                                  ('cv_plus', 'cv', 'csv'), ('eta', 'C', 'archive')]:
        tables = {}
        for source in SOURCES:
            frame = raw.loc[(raw.source == source) & (raw.channel == channel)].copy()
            if name == 'eta':
                # No nearest-temperature substitution for the exact-Tc request.
                frame = frame.loc[np.isclose(frame['T'], TC, rtol=0, atol=tc_atol)]
            if name == 'nu':
                def structure(row):
                    """Return the zero and minimum-wavevector structure factors for row, or
                    None if unavailable.
                    """
                    saved = row.get('structure')
                    if isinstance(saved, np.ndarray):
                        return saved
                    if row.C is None:
                        return None
                    spectrum = np.fft.fft2(row.C).real
                    return np.array([spectrum[0, 0], np.mean([
                        spectrum[1, 0], spectrum[-1, 0], spectrum[0, 1], spectrum[0, -1]])])
                frame['structure'] = frame.apply(structure, axis=1) if len(frame) else pd.Series(dtype=object)
                frame = frame.loc[frame.structure.map(lambda a: a is not None)]
            if name == 'eta':
                frame = frame.loc[frame.C.map(lambda c: c is not None)]
            if frame.duplicated(['version', 'T']).any():
                raise ValueError(f'Duplicate repeat/temperature for {name}, {source}')
            tables[source] = frame
        versions = sorted(set(tables['MC'].version) & set(tables['CatFlow'].version))
        if not versions:
            curves[name] = {}
            coverage.append(dict(observable=name, n_repeats=0, n_points=0, status='missing_paired_data'))
            continue
        # Require the same T grid in every source and repeat. Never interpolate.
        grids = [set(tables[s].loc[tables[s].version == v, 'T']) for s in SOURCES for v in versions]
        temperatures = np.array(sorted(set.intersection(*grids)))
        draws = rng.integers(0, len(versions), (n_boot, len(versions)))
        curves[name] = {}
        for source in SOURCES:
            f = tables[source].set_index(['version', 'T'])
            if not len(temperatures):
                continue
            if name == 'nu':
                spectra = np.array([[f.loc[(v, T), 'structure'] for T in temperatures] for v in versions])
                mean_s = spectra.mean(axis=0)
                bootstrap_s = spectra[draws].mean(axis=1)
                y = xi_from_structure(mean_s[:, 0], mean_s[:, 1], L)
                boot = xi_from_structure(bootstrap_s[:, :, 0], bootstrap_s[:, :, 1], L)
                x = temperatures
            elif name == 'eta':
                matrices = np.array([[f.loc[(v, T), 'C'] for T in temperatures] for v in versions])
                if len(temperatures) != 1:
                    raise ValueError('Ambiguous Tc temperature grid')
                r = np.arange(L//2 + 1)
                per_repeat = .5*(matrices[:, 0, 0, r] + matrices[:, 0, r, 0])
                y = per_repeat.mean(axis=0)
                boot = per_repeat[draws].mean(axis=1)
                x = r
            else:
                matrix = np.array([[f.loc[(v, T), field] for T in temperatures] for v in versions], float)
                y, boot, x = matrix.mean(axis=0), matrix[draws].mean(axis=1), temperatures
            curves[name][source] = dict(x=x, y=y, boot=boot, n_repeats=len(versions))
        coverage.append(dict(observable=name, n_repeats=len(versions), n_points=len(temperatures),
                             status='ok' if len(versions) >= 3 else 'insufficient_repeats'))
    return curves, pd.DataFrame(coverage)


def fit_windows(curves, L, *, temperature_windows=((.025, .10), (.04, .15), (.06, .20)),
                spatial_windows=None, min_points=5, xi_min=2., xi_fraction=1/6,
                require_xi_gate=False):
    """Fit the requested temperature and spatial windows and return the fit table and selected
    points.

    OLS of ln(y) vs ln(x); Cv instead regresses Cv vs -ln(|t|).

    All windows use exactly the same surviving coordinates for both sources.
    Exploratory fits without a measured xi gate are explicitly qualified.
    Windows are never ranked by proximity to exact Ising exponents or R².
    """
    if spatial_windows is None:
        spatial_windows = ((3, L//6), (3, L//4), (4, L//3))
    rows, selections = [], {}
    for name, data in curves.items():
        windows = spatial_windows if name == 'eta' else temperature_windows
        for wi, (lo, hi) in enumerate(windows):
            mask = None
            gate_verified = False
            if all(s in data for s in SOURCES):
                x = data['MC']['x']
                if not np.array_equal(x, data['CatFlow']['x']):
                    raise ValueError('Unpaired coordinates')
                t = (x-TC)/TC
                coord = x if name == 'eta' else np.abs(t)
                mask = (coord >= lo) & (coord <= hi) & (coord > 0)
                if name != 'eta':
                    mask &= t < 0 if name in ('beta', 'cv_minus') else t > 0
                for s in SOURCES:
                    mask &= np.isfinite(data[s]['y'])
                    if not name.startswith('cv'):
                        mask &= data[s]['y'] > 0
                if name != 'eta':
                    gate = np.ones(len(x), bool)
                    for s in SOURCES:
                        xi_data = curves.get('nu', {}).get(s)
                        xi_map = dict(zip(xi_data['x'], xi_data['y'])) if xi_data else {}
                        xi = np.array([xi_map.get(T, np.nan) for T in x])
                        gate &= np.isfinite(xi) & (xi >= xi_min) & (xi <= L*xi_fraction)
                    gate_verified = bool(mask.any() and gate[mask].all())
                    if require_xi_gate or name in ('gamma', 'nu'):
                        mask &= gate
                        gate_verified = bool(mask.any())
                selections[name, wi] = (coord, mask)
            for source in SOURCES:
                row = dict(observable=name, source=source, window=wi, lower=lo, upper=hi,
                           estimate=np.nan, bootstrap_sd=np.nan, ci_low=np.nan, ci_high=np.nan,
                           slope=np.nan, intercept=np.nan, R2=np.nan, n_points=0,
                           bootstrap_valid=0, status='missing_paired_data', xi_gate=gate_verified)
                if mask is not None:
                    c = data[source]
                    row['n_points'] = int(mask.sum())
                    row['n_repeats'] = c['n_repeats']
                    row['status'] = 'insufficient_window_points'
                    if mask.sum() >= min_points:
                        heat = name.startswith('cv')
                        xx = (-1 if heat else 1)*np.log(coord[mask])
                        yy = c['y'][mask] if heat else np.log(c['y'][mask])
                        fit = linregress(xx, yy)
                        sign = -1 if name in ('gamma', 'nu', 'eta') else 1
                        row.update(estimate=sign*fit.slope, slope=fit.slope,
                                   intercept=fit.intercept, R2=fit.rvalue**2)
                        samples = c['boot'][:, mask]
                        valid = np.isfinite(samples).all(axis=1)
                        if not heat:
                            valid &= (samples > 0).all(axis=1)
                        samples = samples[valid]
                        # Compute complete-window slopes in each bootstrap replicate.
                        transformed = samples if heat else np.log(samples)
                        center = xx-xx.mean()
                        slopes = sign*(transformed @ center)/(center @ center)
                        row['bootstrap_valid'] = len(slopes)
                        row['status'] = 'insufficient_repeats'
                        if c['n_repeats'] >= 3 and len(slopes) >= .9*len(c['boot']):
                            row.update(bootstrap_sd=slopes.std(ddof=1),
                                ci_low=np.quantile(slopes, .025), ci_high=np.quantile(slopes, .975),
                                status='spatial_effective_only' if name == 'eta' else
                                    ('xi_screened_effective' if gate_verified else 'exploratory_xi_unverified'))
                        elif c['n_repeats'] >= 3:
                            row['status'] = 'unstable_bootstrap'
                rows.append(row)
    return pd.DataFrame(rows), selections


def plot_fixed_l(curves, fits, selections, L, *, window=1, save_dir=None):
    """Plot the selected fits for L and window, optionally save them and return the figures."""
    labels = dict(beta=r'$\ln\langle |m|\rangle$', gamma=r'$\ln\chi$',
                  nu=r'$\ln\xi$', eta=r'$\ln C(r,T_c)$', cv_minus=r'$C_V$', cv_plus=r'$C_V$')
    figures = {}
    for name, data in curves.items():
        heat = name.startswith('cv')
        fig, ax = plt.subplots(figsize=(10, 8))
        table = fits.loc[(fits.observable == name) & (fits.window == window)]
        for source in SOURCES:
            if source not in data:
                continue
            c = data[source]
            t = (c['x']-TC)/TC
            coord = c['x'] if name == 'eta' else np.abs(t)
            valid = (coord > 0) & np.isfinite(c['y'])
            if name != 'eta':
                # Archives / CSVs store float32 or rounded Tc. Do not turn
                # roundoff at t=0 into a spurious ln|t| ~ -16 data point.
                valid &= ~np.isclose(c['x'], TC, rtol=0, atol=1e-6)
                valid &= t < 0 if name in ('beta', 'cv_minus') else t > 0
            if not heat:
                valid &= c['y'] > 0
            xp = (-1 if heat else 1)*np.log(coord[valid])
            yp = c['y'][valid] if heat else np.log(c['y'][valid])
            ax.plot(xp, yp, linestyle='none', marker=MARKERS[source],
                    color=COLORS[source], alpha=.6, markersize=7 if source=='MC' else 5, zorder=4 if source=='MC' else 3, label='Reference MC' if source=='MC' else source)
            # Percentile point intervals are derived from the same repeat bootstrap.
            if c['n_repeats'] >= 3 and valid.any():
                for j in np.flatnonzero(valid):
                    b = c['boot'][:, j]
                    b = b[np.isfinite(b) & ((b > 0) if not heat else True)]
                    if len(b) >= .9*len(c['boot']):
                        low, high = np.quantile(b if heat else np.log(b), [.025, .975])
                        xj = (-1 if heat else 1)*np.log(coord[j])
                        ax.vlines(xj, low, high, color=COLORS[source], alpha=.35)
                        ax.plot([xj, xj], [low, high], linestyle='none',
                                marker='_', markersize=6, markeredgewidth=1,
                                color=COLORS[source], alpha=.35)
            row = table.loc[table.source == source].iloc[0]
            if np.isfinite(row.estimate):
                _, mask = selections[name, window]
                xx = (-1 if heat else 1)*np.log(coord[mask])
                order = np.argsort(xx)
                symbol = 'A' if heat else '$\\' + name + r'_{\mathrm{eff}}$'
                uncertainty = f" ± {row.bootstrap_sd:.4f}" if np.isfinite(row.bootstrap_sd) else ' (SE unavailable)'
                ax.plot(xx[order], row.intercept + row.slope*xx[order], '--', color=COLORS[source],
                    label=('Reference MC' if source=='MC' else source) + f' {symbol} = {row.estimate:.3f}{uncertainty}')
                ax.scatter(xx, c['y'][mask] if heat else np.log(c['y'][mask]),
                           marker=MARKERS[source], color=COLORS[source], s=60 if source=='MC' else 35, zorder=6 if source=='MC' else 5)
        if len(table):
            row = table.iloc[0]
            if row.upper > row.lower and row.lower > 0:
                limits = np.log([row.lower, row.upper])*(-1 if heat else 1)
                ax.axvspan(min(limits), max(limits), color='gray', alpha=.09,
                           label=f'Window [{row.lower:g}, {row.upper:g}]')
            if not np.isfinite(table.estimate).any():
                ax.text(.04, .06, 'Fit unavailable: insufficient paired window data',
                        transform=ax.transAxes, fontsize=15, wrap=True)
        ax.set_xlabel(r'$\ln r$' if name == 'eta' else (r'$-\ln |t|$' if heat else r'$\ln |t|$'), fontsize=26)
        ax.set_ylabel(labels[name], fontsize=26)
        ax.tick_params(axis='both', which='major', labelsize=16, width=2, length=7)
        ax.grid(True, linestyle='--', alpha=.25)
        ax.legend(fontsize=20, frameon=False)
        fig.tight_layout()
        print(f'Fixed L={L}; {name}; effective only; window={window}; '
              + '; '.join(f'{r.source}: {r.status}' for r in table.itertuples()))
        if heat:
            print('The 2D Ising model has a logarithmic singularity (α = 0). This fit estimates the logarithmic amplitude A.')
            print('Relative error in α is undefined because the theoretical value is zero. A and α are distinct quantities.')
            for r in table.itertuples():
                value = f'{r.estimate:.6f}' if np.isfinite(r.estimate) else 'unavailable'
                print(f'{r.source}: logarithmic amplitude A={value}')
        else:
            theory = {'beta': 1/8, 'gamma': 7/4, 'nu': 1., 'eta': 1/4}[name]
            print(f'2D Ising prediction in the thermodynamic limit: {name}={theory:g}')
            print('Relative error = |effective estimate − theory| / |theory| × 100%')
            for r in table.itertuples():
                if np.isfinite(r.estimate):
                    relative_error = 100*abs(r.estimate-theory)/abs(theory)
                    uncertainty = (f' ± {r.bootstrap_sd:.6f} (bootstrap SD)'
                                   if np.isfinite(r.bootstrap_sd) else ' (bootstrap SD unavailable)')
                    print(f'{r.source}: {name}_eff={r.estimate:.6f}{uncertainty}; '
                          f'theory={theory:g}, relative error={relative_error:.3f}%')
                else:
                    print(f'{r.source}: theory={theory:g}, relative error unavailable '
                          f'({r.status})')
            print('Relative error measures the deviation from theory. It does not quantify statistical uncertainty. A fit at a single L yields an effective exponent.')
        if save_dir is not None:
            out = Path(save_dir)
            out.mkdir(parents=True, exist_ok=True)
            for suffix in ('png', 'pdf'):
                fig.savefig(out/f'Ising_fixed_L{L}_{name}.{suffix}', dpi=180, bbox_inches='tight')
        figures[name] = fig
        plt.show()
    return figures
