"""Compact Potts E/m and permutation-invariant order-parameter Fourier modes.

The storage lifecycle matches Ising: one temperature archive and one completed
manifest per lattice/version/source. Potts has a vector order parameter rather
than a signed Ising spin; its connected susceptibility is named chi_vector.
"""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import torch

from .lattice_field_mcmc.matter_fields.nearest_neighbor_coupling.spin_distribution_stats import SpinDistributionStats


def collect_critical_samples(spins, *, q, J=1., n_chains=None, decorrelate=None,
                             batch_size=256):
    """Return per-sample Potts observables and Fourier modes from spins with the given chain
    layout.
    """
    if (spins.ndim != 3 or not len(spins) or spins.shape[1] != spins.shape[2]
            or spins.shape[1] < 2 or q < 2 or batch_size <= 0):
        raise ValueError('Expected nonempty [samples,L,L], L>=2 and q>=2')
    if not torch.all((spins >= 0) & (spins < q) & (spins == spins.long())):
        raise ValueError('Potts labels must be integers in [0,q)')
    n, L = len(spins), spins.shape[-1]
    if n_chains is not None and (n_chains <= 0 or n % n_chains or decorrelate is None or decorrelate <= 0):
        raise ValueError('MC samples require complete chains and a positive interval')
    phase = np.exp(-2j*np.pi*np.arange(L)/L)
    energies, magnetizations, modes = [], [], []
    for batch in spins.split(batch_size):
        s = batch.detach().cpu().numpy()
        energies.append(-J*((s == np.roll(s, 1, axis=1)).sum((1, 2))
                            + (s == np.roll(s, 1, axis=2)).sum((1, 2))))
        # Centered q-channel indicators form a regular simplex. The q/(q-1)
        # normalization makes the vector norm and q=2 susceptibility match Ising.
        fields = (s[:, None] == np.arange(q)[None, :, None, None]).astype(float)-1/q
        zero = fields.sum((2, 3))
        modes.append(np.stack([zero, fields.sum(axis=3)@phase,
                               fields.sum(axis=2)@phase], axis=-1))
        maximum_count = zero.max(axis=1)+L**2/q
        magnetizations.append((q*maximum_count-L**2)/(q-1))
    index = np.arange(n, dtype=np.int64)
    per_chain = n//n_chains if n_chains is not None else n
    return dict(energy_total=np.concatenate(energies),
                magnetization_total=np.concatenate(magnetizations),
                fourier_modes=np.concatenate(modes).astype(np.complex128),
                chain_id=index//per_chain if n_chains is not None else np.full(n, -1, np.int64),
                sample_in_chain=index % per_chain,
                sweep_index=(index % per_chain+1)*decorrelate if n_chains is not None else np.full(n, -1, np.int64))


def summarize_modes(modes, L, T, q):
    """Return vector susceptibility, structure factors and correlation length from modes at L,
    T and q.
    """
    modes = np.asarray(modes, np.complex128)
    if (modes.ndim != 3 or modes.shape[1:] != (q, 3) or not len(modes)
            or not np.isfinite(modes).all() or L < 2 or T <= 0 or not np.isfinite(T)):
        raise ValueError('Need finite [samples,q,3] modes, L>=2, T>0')
    structure = (q/(q-1)*np.mean(np.abs(modes-modes.mean(axis=0))**2,
                                axis=0).sum(axis=0)/L**2)
    s0, sk = float(structure[0]), float(structure[1:].mean())
    xi = np.sqrt(s0/sk-1)/(2*np.sin(np.pi/L)) if s0 > 0 and sk > 0 and s0 >= sk else np.nan
    status = ('ok' if np.isfinite(xi) else 'nonpositive_Skmin' if sk <= 0
              else 'nonpositive_S0' if s0 <= 0 else 'negative_radicand')
    return dict(chi_vector=s0/T, S0_connected=s0, Skmin_connected=sk,
                xi_second_moment=float(xi), xi_status=status)


def _hash(path):
    """Return the SHA-256 hex digest of the file at path."""
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class CriticalRunWriter:
    """Archive one Potts run by temperature and write a completion manifest for its samples.

    A manifest is written only after the entire requested grid is complete.
    """
    def __init__(self, data_dir, *, L, q, version, source, temperatures,
                 metadata, n_chains=None, decorrelate=None):
        """Prepare the archive paths, temperature grid and metadata for a single run."""
        if source not in ('MC', 'CatFlow') or L < 2 or q < 2 or version < 1:
            raise ValueError('Invalid run identity')
        temperatures = np.asarray(temperatures, dtype=np.float32).astype(float)
        if (temperatures.ndim != 1 or not len(temperatures) or not np.isfinite(temperatures).all()
                or (temperatures <= 0).any() or len(np.unique(temperatures)) != len(temperatures)):
            raise ValueError('Need distinct positive float32 temperatures')
        self.directory = Path(data_dir)/'analysis'/'critical_samples'/f'L{L}_v{version}'/source
        self.temperatures = temperatures
        self.metadata = dict({k: 'unknown' if v is None else v for k, v in metadata.items()},
                             L=int(L), q=int(q), version=int(version), source=source,
                             schema_version=1, J=float(metadata.get('J', 1.)),
                             n_chains=-1 if n_chains is None else int(n_chains),
                             decorrelate=-1 if decorrelate is None else int(decorrelate),
                             connected_convention='site_mean',
                             correlation_convention='global_occupancy',
                             fourier_convention='unnormalized_negative_phase',
                             order_parameter='centered_occupancy_vector',
                             structure_normalization='q/(q-1)',
                             sample_order='chain_major' if source == 'MC' else 'generation_order')
        if self.directory.exists():
            shutil.rmtree(self.directory)
        self.directory.mkdir(parents=True)
        self.n_chains, self.decorrelate = n_chains, decorrelate
        self.rows, self.files, self.finished = [], [], False

    def add(self, spins, temperature):
        """Archive spins at temperature and return the derived observables for that point."""
        if self.finished:
            raise RuntimeError('Version already complete')
        T = float(np.float32(temperature))
        if T not in self.temperatures or any(r['Temperature'] == T for r in self.rows):
            raise ValueError('Unexpected or duplicate temperature')
        L, q, J = (self.metadata[k] for k in ('L', 'q', 'J'))
        if spins.shape[-2:] != (L, L):
            raise ValueError('Lattice shape does not match run identity')
        samples = collect_critical_samples(spins, q=q, J=J,
                    n_chains=self.n_chains, decorrelate=self.decorrelate)
        obs = summarize_modes(samples['fourier_modes'], L, T, q)
        if np.isclose(T, J/np.log(1+np.sqrt(q)), atol=1e-6, rtol=0):
            stats = SpinDistributionStats(kind='potts', L=L, J=J, q=q)
            for chunk in spins.split(256):
                stats.update(chunk)
            samples['C_2d'] = stats.result(T)['C_2d']
        path = self.directory/f'T{T:.9g}.npz'
        with path.open('xb') as stream:
            np.savez_compressed(stream, **samples, **self.metadata, temperature=T, n_samples=len(spins))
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
        frame.to_csv(summary, index=False, mode='x')
        manifest = dict(self.metadata, complete=True, temperatures=actual.tolist(),
                        summary_path=summary.name, summary_sha256=_hash(summary), samples=self.files)
        path = self.directory/'manifest.json'
        with path.open('x') as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
        self.finished = True
        return str(path.resolve())
