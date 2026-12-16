"""Read complete paired batches created by the public inference notebooks."""
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from Potts_model.paper_analysis import peak

SOURCES = ('MC', 'CatFlow')


def checked(path, root):
    """Return the resolved path or raise an error if it falls outside root."""
    path = path.resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError(f'File outside the chosen data directory: {path}')
    return path


def match(df, expected, path):
    """Check df against expected run metadata and report path on mismatch."""
    for key, value in expected.items():
        if key not in df or df.empty or not df[key].eq(value).all():
            raise ValueError(f'Mismatch in {key}, expected {value} in {path}')


@dataclass
class Group:
    """Group matched run records and observable tables by model, training setup and evaluation
    grid.
    """
    directory: Path
    tag: str
    model: str
    q: int | None
    L0: int
    train_step: float
    eval_step: float
    ensemble: int
    frames: dict = field(default_factory=dict)
    records: list = field(default_factory=list)
    training: pd.DataFrame | None = None
    settings: tuple | None = None

    @property
    def name(self):
        """Return the group tag with its evaluation temperature spacing."""
        return f'{self.tag}_eval{self.eval_step:.10g}'

    @property
    def sizes(self):
        """Return the sorted lattice sizes present in the group."""
        return sorted({L for L, _, _ in self.frames})

    @property
    def tc(self):
        """Return the exact transition temperature for the group's Ising or Potts model."""
        return (2 if self.q is None else 1) / np.log1p(np.sqrt(self.q or 2))

    def versions(self, L):
        """Return sorted MC run versions for size L."""
        return sorted(v for size, v, s in self.frames if L == size and s == 'MC')

    def grid(self, L):
        """Return the group's reference temperature grid for L."""
        return self.frames[L, self.versions(L)[0], 'MC'].Temperature.to_numpy(float)

    def values(self, L, source, key):
        """Return an array of observable key by version and temperature for L and source."""
        return np.array([self.frames[L, v, source][key].to_numpy(float) for v in self.versions(L)])

    def add(self, row, root, batch):
        """Validate the run row and batch under root and add their paired tables to this group."""
        ising = self.q is None
        L = int(row.L)
        v = int(row.version_idx if ising else row.version)
        tag = row.version_data if ising else row.run_tag
        if (L, v, 'MC') in self.frames:
            raise ValueError(f'Duplicate batch for {self.name}, L={L}, version={v}')
        expected = dict(L=L, L0=self.L0, model_tag=self.tag, run_tag=tag, seed=row.seed,
                        training_delta_T=self.train_step, inference_delta_T=self.eval_step,
                        training_ensemble_size=self.ensemble, checkpoint_filename=row.checkpoint_filename)
        if not ising:
            if row.J != 1:
                raise ValueError('The supplied reference temperatures require J=1')
            expected.update(q=self.q, version=v, batch_id=row.batch_id, J=row.J,
                            checkpoint_sha256=row.checkpoint_sha256, seed_mc=row.seed_mc)
        grid = self.grid(L) if L in self.sizes else None
        options = [('run', key, getattr(row,key)) for key in
                   ('generation_steps','mc_chains','thermalization','decorrelation','checkpoint_sha256')
                   if hasattr(row,key)]
        paths = (row.mc_path, row.catflow_path) if ising else (row.mc_observables_path, row.cat_observables_path)
        for source, saved in zip(SOURCES, paths):
            # Absolute paths in historical exports must never redirect a read.
            name = Path(str(saved).replace('\\','/')).name
            path = checked(self.directory / 'observables' / name, root)
            df = pd.read_csv(path).sort_values('Temperature').reset_index(drop=True)
            match(df, dict(expected, source=source), path)
            fields = ['Temperature','Magnetization','Susceptibility','Binder_Cumulant','m2_mean','n_samples']
            t = df.Temperature.to_numpy(float)
            if (len(df) != row.n_temperatures or not np.isfinite(df[fields]).all().all()
                    or np.any(np.diff(t) <= 0) or not df.n_samples.gt(0).all()
                    or (grid is not None and not np.array_equal(grid, t))):
                raise ValueError(f'Incomplete curve or mismatched temperature grid in {path}')
            grid = t
            for key in ['n_samples','num_generation_steps','solver','checkpoint_sha256','n_chains']:
                if key in df and df[key].notna().any():
                    if df[key].nunique(dropna=False) != 1:
                        raise ValueError(f'Inconsistent {key} in {path}')
                    options.append((source,key,df[key].iloc[0]))
            self.frames[L, v, source] = df
            self.records.append(dict(group=self.name, model=self.model, model_tag=self.tag, source=source,
                L=L, L0=self.L0, version=v, seed=row.seed, n_samples=int(df.n_samples.iloc[0]),
                training_step=self.train_step, evaluation_step=self.eval_step,
                batch=batch.relative_to(root).as_posix(), relative_path=path.relative_to(root).as_posix(),
                sha256=sha256(path.read_bytes()).hexdigest()))
        if self.settings is not None and self.settings != tuple(options):
            raise ValueError(f'Incompatible sampling or checkpoint settings in {batch}')
        self.settings = tuple(options)


def discover(data, models=('ising','potts'), tags=(), versions=()):
    """Return groups of matched runs from completed manifests filtered by models, tags and
    versions.
    """
    root = Path(data).resolve()
    groups = {}
    for family in models:
        if family not in ('ising','potts'):
            raise ValueError(f'Unknown family {family}')
        for batch in sorted((root/family).rglob('analysis/batches/*_Batch_*.csv')):
            batch = checked(batch, root)
            folder = batch.parents[2]
            summary = pd.read_csv(batch)
            if summary.empty:
                raise ValueError(f'Empty batch {batch}')
            for row in summary.itertuples():
                if tags and row.model_tag not in tags:
                    continue
                version = int(row.version_idx if family=='ising' else row.version)
                if versions and version not in versions:
                    continue
                if row.complete != True or int(row.n_temperatures) < 1:
                    raise ValueError(f'Incomplete batch in {batch}')
                q = None if family == 'ising' else int(row.q)
                model = 'Ising' if q is None else f'Potts_q{q}'
                if (not str(row.model_tag).startswith(model+'_') or folder.name != 'model_'+row.model_tag
                        or Path(row.checkpoint_filename).stem != row.model_tag):
                    raise ValueError(f'Unexpected model identity in {batch}')
                g = Group(folder, row.model_tag, model, q, int(row.L0), row.training_delta_T,
                          row.inference_delta_T, int(row.training_ensemble_size))
                if groups.setdefault(g.name, g).directory != folder:
                    raise ValueError(f'Ambiguous group {g.name}')
                groups[g.name].add(row, root, batch)
    for g in groups.values():
        for L in g.sizes:
            seeds = [g.frames[L,v,'MC'].seed.iloc[0] for v in g.versions(L)]
            if len(set(seeds)) != len(seeds):
                raise ValueError(f'Duplicated seeds for {g.name} at L={L}')
        files = list((g.directory/'training').glob('*.csv'))
        if len(files) > 1:
            raise ValueError(f'Ambiguous training curves in {g.directory}')
        if files:
            f = checked(files[0], root)
            train = pd.read_csv(f).sort_values('Temperature')
            if g.q is not None:
                match(train, dict(model_tag=g.tag, L=g.L0, q=g.q), f)
            if train.Temperature.duplicated().any() or not np.isfinite(train[['Temperature','Susceptibility']]).all().all():
                raise ValueError(f'Invalid training curve in {f}')
            if len(train)>1 and not np.allclose(np.diff(train.Temperature),g.train_step,atol=1e-6,rtol=0):
                raise ValueError(f'Unexpected training grid in {f}')
            g.training = train
            for rec in g.records:
                rec['training_path'] = f.relative_to(root).as_posix()
                rec['training_sha256'] = sha256(f.read_bytes()).hexdigest()
    return list(groups.values())


def relative(value, reference):
    """Return the absolute percentage difference of value from reference or NaN for an invalid
    reference.
    """
    return 100 * abs(value-reference)/abs(reference) if np.isfinite(reference) and reference else np.nan


def paired_errors(g):
    """Yield peak and curve errors for each matched CatFlow and MC pair in g."""
    for L in g.sizes:
        for v in g.versions(L):
            a,b = (g.frames[L,v,s].Susceptibility.to_numpy() for s in SOURCES)
            mc,cf = (peak(g.grid(L), x) for x in (a,b))
            m_error = (g.frames[L,v,'CatFlow'].Magnetization.to_numpy()
                       - g.frames[L,v,'MC'].Magnetization.to_numpy())
            yield dict(group=g.name,model=g.model,L=L,L0=g.L0,ensemble=g.ensemble,
                       train_step=g.train_step,eval_step=g.eval_step,version=v,
                       **{s+'_'+k:x for s,p in zip(SOURCES,(mc,cf)) for k,x in p.items()},
                       temperature_error_pct=relative(cf['T'],mc['T']),
                       height_error_pct=relative(cf['height'],mc['height']),
                       MAE=np.mean(abs(b-a)),MSE=np.mean((b-a)**2),
                       m_MAE=np.mean(abs(m_error)),m_MSE=np.mean(m_error**2))
