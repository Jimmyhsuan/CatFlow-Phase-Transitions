"""Compact, versioned per-temperature data for signed chi and second-moment xi.

Fourier convention: F(k)=sum_x s(x) exp(-ik.x), modes (0,0),(1,0),(0,1).
The connected estimator subtracts ensemble site means, never each sample's m.
Each lattice/version/source has one dataset; reruns replace it.
Incomplete versions cannot be read as a cohort.
"""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import torch

if __package__:
    from .lattice_field_mcmc.matter_fields.nearest_neighbor_coupling.spin_distribution_stats import (
        compute_ising_sample_observables, compute_ising_thermodynamics, SpinDistributionStats,
    )
else:
    from lattice_field_mcmc.matter_fields.nearest_neighbor_coupling.spin_distribution_stats import (
        compute_ising_sample_observables, compute_ising_thermodynamics, SpinDistributionStats,
    )

TC = 2/np.log(1+np.sqrt(2))


def xi_from_structure(s0, sk, L):
    """Return the second-moment length from s0 and sk at size L, leaving invalid modes as NaN."""
    s0, sk = np.broadcast_arrays(np.asarray(s0, float), np.asarray(sk, float))
    value = np.full(s0.shape, np.nan)
    valid = np.isfinite(s0) & np.isfinite(sk) & (s0 > 0) & (sk > 0) & (s0 >= sk)
    value[valid] = np.sqrt(s0[valid]/sk[valid]-1)/(2*np.sin(np.pi/L))
    return float(value) if value.ndim == 0 else value


def summarize_modes(modes, L, T):
    """Return magnetization, susceptibility and correlation statistics from Fourier modes at L
    and T.
    """
    modes = np.asarray(modes, np.complex128)
    if (modes.ndim != 2 or modes.shape[1] != 3 or not len(modes)
            or not np.isfinite(modes).all() or L < 2 or not np.isfinite(T) or T <= 0):
        raise ValueError('Need finite [samples,3] modes, L>=2, T>0')
    # Center first to avoid cancellation between two nearly equal second moments.
    structure = np.mean(np.abs(modes-modes.mean(axis=0))**2, axis=0)/L**2
    s0, sk = float(structure[0]), float(structure[1:].mean())
    xi = xi_from_structure(s0, sk, L)
    status = ('ok' if np.isfinite(xi) else 'nonpositive_Skmin' if sk <= 0 else
              'nonpositive_S0' if s0 <= 0 else 'negative_radicand')
    return dict(mean_signed_magnetization=float(modes[:, 0].real.mean()/L**2),
                chi_signed=s0/T, S0_connected=s0, Skmin_connected=sk,
                xi_second_moment=xi, xi_status=status)


def collect_critical_samples(spins, *, n_chains=None, decorrelate=None, batch_size=256):
    """Return per-sample observables and Fourier modes for spins with the specified chain
    layout.

    MC sampler returns chain-major flattened [chain, sample_in_chain, L, L].
    CatFlow samples have no chain identity; their chain/sweep fields are -1.
    """
    if spins.ndim != 3 or not len(spins) or spins.shape[1] != spins.shape[2] or spins.shape[1] < 2:
        raise ValueError('Expected nonempty [samples,L,L], L>=2')
    n, L = len(spins), spins.shape[-1]
    if n_chains is not None and (n_chains <= 0 or n % n_chains or decorrelate is None or decorrelate <= 0):
        raise ValueError('MC samples must form complete chains with a positive sampling interval')
    phase = np.exp(-2j*np.pi*np.arange(L)/L)
    energies, magnetizations, modes = [], [], []
    for batch in spins.split(batch_size):
        obs = compute_ising_sample_observables(batch, J=1.)
        e = obs['energy_total'].detach().cpu().numpy()
        m = obs['magnetization_total'].detach().cpu().numpy()
        s = batch.detach().cpu().numpy().astype(np.float64)
        modes.append(np.column_stack([m, s.sum(axis=2)@phase, s.sum(axis=1)@phase]))
        energies.append(e)
        magnetizations.append(m)
    index = np.arange(n, dtype=np.int64)
    per_chain = n//n_chains if n_chains is not None else n
    return dict(energy_total=np.concatenate(energies), magnetization_total=np.concatenate(magnetizations),
                fourier_modes=np.concatenate(modes).astype(np.complex128),
                chain_id=index//per_chain if n_chains is not None else np.full(n, -1, np.int64),
                sample_in_chain=index % per_chain,
                sweep_index=(index % per_chain+1)*decorrelate if n_chains is not None else np.full(n, -1, np.int64))


def _hash(path):
    """Return the SHA-256 hex digest of the file at path."""
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


class CriticalRunWriter:
    """Save spin samples by temperature and produce a completion manifest for one source and
    version.

    One source/version. Reruns replace its files; manifest.json commits completion.
    """
    def __init__(self, data_dir, *, L, version, source,
                 temperatures, metadata, n_chains=None, decorrelate=None):
        """Prepare the archive paths, temperature grid and metadata for a single run."""
        if source not in ('MC', 'CatFlow'):
            raise ValueError('source must be MC or CatFlow')
        if int(L) != L or L < 2 or int(version) != version or version < 1:
            raise ValueError('Need integer L>=2 and version>=1')
        self.directory = (Path(data_dir)/'analysis'/'critical_samples'/
                          f'L{L}_v{version}'/source)
        self.temperatures = np.asarray(temperatures, dtype=np.float32).astype(float)
        if (not len(self.temperatures) or not np.isfinite(self.temperatures).all()
                or (self.temperatures <= 0).any() or len(np.unique(self.temperatures)) != len(self.temperatures)):
            raise ValueError('Need distinct positive float32 temperatures')
        # Validate before removing the previous version, including its old grid.
        if self.directory.exists():
            shutil.rmtree(self.directory)
        self.directory.mkdir(parents=True)
        self.metadata = dict(metadata, L=int(L), version=int(version),
                             source=source, J=1., schema_version=1,
                             n_chains=-1 if n_chains is None else int(n_chains),
                             decorrelate=-1 if decorrelate is None else int(decorrelate),
                             connected_convention='site_mean', fourier_convention='unnormalized_negative_phase',
                             sample_order='chain_major' if source == 'MC' else 'generation_order')
        self.n_chains, self.decorrelate = n_chains, decorrelate
        self.rows = []
        self.files = []
        self.finished = False

    def add(self, spins, temperature):
        """Archive spins at temperature and return the derived observables for that point."""
        if self.finished:
            raise RuntimeError('Version already complete')
        T = float(np.float32(temperature))
        if T not in self.temperatures or any(r['Temperature'] == T for r in self.rows):
            raise ValueError('Unexpected or duplicate temperature')
        if spins.shape[-2:] != (self.metadata['L'],)*2:
            raise ValueError('Lattice shape does not match run identity')
        samples = collect_critical_samples(spins, n_chains=self.n_chains, decorrelate=self.decorrelate)
        L = self.metadata['L']
        obs = summarize_modes(samples['fourier_modes'], L, T)
        # Retain exact-Tc C(r) in this same execution, so eta need not borrow an old ensemble.
        if np.isclose(T, TC, atol=1e-6, rtol=0):
            stats = SpinDistributionStats(kind='ising', L=L, J=1.)
            for chunk in spins.split(256):
                stats.update(chunk)
            samples['C_2d'] = stats.result(T)['C_2d']
        path = self.directory/f'T{T:.9g}.npz'
        with path.open('xb') as f:
            np.savez_compressed(f, **samples, **self.metadata, temperature=T, n_samples=len(spins))
        row = dict(Temperature=T, **obs, critical_sample_path=str(path.resolve()))
        self.rows.append(row)
        self.files.append(dict(path=path.name, sha256=_hash(path), temperature=T))
        return {k:v for k,v in row.items() if k != 'Temperature'}

    def finish(self, observables, observables_path):
        """Validate observables and their file, write the completion manifest and return its
        absolute path.
        """
        if self.finished:
            raise RuntimeError('Version already complete')
        actual = np.array([r['Temperature'] for r in self.rows])
        if (not np.array_equal(actual, self.temperatures)
                or not np.array_equal(np.asarray(observables.Temperature, np.float32).astype(float), actual)):
            raise ValueError('Incomplete or reordered temperature coverage')
        frame = observables.copy()
        for key, value in self.metadata.items():
            frame[key] = value
        frame['legacy_observables_path'] = str(observables_path)
        summary = self.directory/'observables.csv'
        with summary.open('x') as f:
            frame.to_csv(f, index=False)
        manifest = dict(self.metadata, complete=True, temperatures=actual.tolist(),
                        summary_path=summary.name, summary_sha256=_hash(summary), samples=self.files)
        manifest_path = self.directory/'manifest.json'
        with manifest_path.open('x') as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        self.finished = True
        return str(manifest_path.resolve())


def load_critical_versions(data_dir, *, L, train_L, versions, model_tag,
                            training_delta_T, inference_delta_T):
    """Return recomputed observables and an inventory for complete paired versions at the
    selected settings.

    Read complete paired versions; recompute from sample modes.

    Never fall back to legacy CSVs/archives to repair an incomplete version.
    Hashes and metadata bind summaries and samples to the same ensemble.
    """
    rows, inventory, grids = [], [], []
    for source in ('MC', 'CatFlow'):
        for version in versions:
            directory = Path(data_dir)/'analysis'/'critical_samples'/f'L{L}_v{version}'/source
            manifest_path = directory/'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            expected = dict(L=L, L0=train_L, version=int(version),
                            source=source, model_tag=model_tag, training_delta_T=training_delta_T,
                            inference_delta_T=inference_delta_T, J=1., schema_version=1,
                            connected_convention='site_mean', fourier_convention='unnormalized_negative_phase')
            def check(record):
                """Raise an error if record disagrees with the expected run metadata."""
                for key, value in expected.items():
                    if key not in record or record[key] != value:
                        raise ValueError(f'Incompatible {key}: {manifest_path}')
            check(manifest)
            if manifest.get('complete') is not True:
                raise ValueError(f'Incomplete version: {directory}')
            temperatures = manifest['temperatures']
            if (len(temperatures) != len(set(temperatures))
                    or temperatures != [item['temperature'] for item in manifest['samples']]):
                raise ValueError(f'Invalid manifest temperature grid: {directory}')
            grids.append(temperatures)
            summary = directory/manifest['summary_path']
            if _hash(summary) != manifest['summary_sha256']:
                raise ValueError(f'Summary hash mismatch: {summary}')
            frame = pd.read_csv(summary)
            if not np.array_equal(np.asarray(frame.Temperature, np.float32).astype(float), temperatures):
                raise ValueError(f'Summary temperature mismatch: {summary}')
            for item in manifest['samples']:
                path = directory/item['path']
                if _hash(path) != item['sha256']:
                    raise ValueError(f'Sample hash mismatch: {path}')
                with np.load(path, allow_pickle=False) as z:
                    check({key:z[key].item() for key in expected})
                    T = float(z['temperature'])
                    if T != item['temperature'] or len(z['fourier_modes']) != int(z['n_samples']):
                        raise ValueError(f'Invalid samples: {path}')
                    stats = summarize_modes(z['fourier_modes'], L, T)
                    E, M = z['energy_total'], z['magnetization_total']
                    if not np.array_equal(z['fourier_modes'][:, 0], M):
                        raise ValueError(f'F(0) disagrees with signed magnetization: {path}')
                    obs = compute_ising_thermodynamics(E/L**2, M/L**2, L, T)
                    C = np.asarray(z['C_2d'], float) if 'C_2d' in z else None
                    row = dict(source=source, version=version, T=round(T, 6),
                               mabs=obs['mean_abs_magnetization'], cv=obs['specific_heat_per_spin'],
                               chi=stats['chi_signed'], xi=stats['xi_second_moment'], C=C,
                               structure=np.array([stats['S0_connected'], stats['Skmin_connected']]),
                               input_path=str(path))
                    rows.extend([dict(row, channel='csv'), dict(row, channel='archive')])
                    inventory.append(dict(source=source, version=version, format='critical_samples',
                        n_T=1, Tmin=T, Tmax=T, input_path=str(path), n_samples=len(M),
                        seed=int(z['seed']), status=stats['xi_status']))
    if not grids or any(grid != grids[0] for grid in grids[1:]):
        raise ValueError('Requested MC/CatFlow repeats do not share the same temperature grid')
    return pd.DataFrame(rows), pd.DataFrame(inventory)
