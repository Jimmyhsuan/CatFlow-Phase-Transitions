"""Shared 2D Ising analysis: JSD, logarithmic derivatives and FSS.

Notebook imports work both from the repository root and from Ising_model/.
To analyze saved JSD samples from the command line::

    python -m Ising_model.analysis_functions --input-dir INPUT --output-dir NEW_OUTPUT

E denotes total energy; m denotes magnetization per spin. For beta=1/T,
d_beta log(<|m|^k>) = <E> - <E |m|^k>/<|m|^k>. For CatFlow this
covariance identity is a proxy. Numerical derivatives use -T**2*d_T log(<|m|^k>).
Missing or unresolved peaks retain explicit status values and NaN estimates.
"""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import linregress

if __package__:
    from .lattice_field_mcmc.matter_fields.nearest_neighbor_coupling.spin_distribution_stats import (
        compute_js_divergence, compute_ising_sample_observables,
    )
else:
    from lattice_field_mcmc.matter_fields.nearest_neighbor_coupling.spin_distribution_stats import (
        compute_js_divergence, compute_ising_sample_observables,
    )


if __package__:
    from .data_naming import observable_filename, training_filename, cohort_identity, resolve_csv_path, select_csv_dataset, observable_filename_for_run, resolve_dataset_path
else:
    from data_naming import observable_filename, training_filename, cohort_identity, resolve_csv_path, select_csv_dataset, observable_filename_for_run, resolve_dataset_path



# JSD sample archive I/O

def save_jsd_samples(spins, temperature, path, *, J=1.0, seed=None,
                     n_chains=None, decorrelate=None, metadata=None):
    """Save total energy and signed magnetization for spins at temperature and return path.

    A new path is required so an existing research archive is never replaced.
    MC chain metadata describes the sampling procedure, not independence.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"JSD sample archive already exists: {path}")
    if spins.ndim != 3 or spins.shape[0] == 0 or spins.shape[-1] != spins.shape[-2]:
        raise ValueError("Expected [samples, L, L] square spins")
    if not np.isfinite(J) or J <= 0:
        raise ValueError("J must be finite and positive")
    energy_chunks, magnetization_chunks = [], []
    for batch in spins.split(256):
        observables = compute_ising_sample_observables(batch, J)
        energy_chunks.append(observables["energy_total"].detach().cpu().numpy())
        magnetization_chunks.append(observables["magnetization_total"].detach().cpu().numpy())
    energy = np.concatenate(energy_chunks)
    magnetization = np.concatenate(magnetization_chunks)
    if not np.allclose(energy/J, np.rint(energy/J), atol=1e-8):
        raise ValueError("Expected integer Ising energies in units of J")
    if not np.allclose(magnetization, np.rint(magnetization), atol=1e-8):
        raise ValueError("Expected integer Ising magnetizations")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, energy_total=energy, magnetization_total=magnetization,
        temperature=float(temperature), L=spins.shape[-1], J=float(J),
        n_samples=spins.shape[0], seed=-1 if seed is None else int(seed),
        n_chains=-1 if n_chains is None else int(n_chains),
        decorrelate=-1 if decorrelate is None else int(decorrelate),
        **(metadata or {}),
    )
    return path


# JSD distributions and exported curves

NAME = re.compile(r"^Ising_(MC|Cat)_L(\d+)_(.+)_T([\d.]+)\.npz$")


def read_archive(path):
    """Return validated samples and metadata from the current or legacy archive at path."""
    with np.load(path, allow_pickle=False) as archive:
        needed = {"energy_total", "magnetization_total", "temperature", "L", "J"}
        if not needed.issubset(archive.files):
            raise ValueError(f"Missing sample observables or metadata: {path}")
        data = {key: archive[key] for key in needed}
        data["seed"] = int(archive["seed"]) if "seed" in archive else -1
        data["n_chains"] = int(archive["n_chains"]) if "n_chains" in archive else -1
        data["decorrelate"] = int(archive["decorrelate"]) if "decorrelate" in archive else -1
        for key in ('L0', 'training_delta_T', 'inference_delta_T', 'model_tag', 'run_tag', 'phase'):
            if key in archive:
                data[key] = archive[key].item()
    data["temperature"] = float(data["temperature"])
    data["L"] = int(data["L"])
    data["J"] = float(data["J"])
    for key in ("energy_total", "magnetization_total"):
        values = np.asarray(data[key], dtype=np.float64)
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError(f"Invalid {key}: {path}")
        data[key] = values
    if len(data["energy_total"]) != len(data["magnetization_total"]):
        raise ValueError(f"Mismatched sample lengths: {path}")
    if data["L"] <= 0 or data["J"] <= 0 or data["temperature"] <= 0:
        raise ValueError(f"Invalid Ising metadata: {path}")
    return data


def probability_masses(a, b, *, method="discrete", bins=60):
    """Return mass functions on shared support for total energy or signed magnetization samples
    a and b.
    """
    a, b = np.asarray(a), np.asarray(b)
    if method == "discrete":
        support = np.union1d(a, b)
        pa = np.searchsorted(support, a)
        pb = np.searchsorted(support, b)
        return np.bincount(pa, minlength=len(support))/len(a), np.bincount(pb, minlength=len(support))/len(b)
    if method == "histogram":
        edges = np.histogram_bin_edges(np.concatenate((a, b)), bins=bins)
        # A constant sample requires an explicit nonzero-width common bin.
        if edges[0] == edges[-1]:
            edges = np.array([edges[0] - 0.5, edges[0] + 0.5])
        ca, _ = np.histogram(a, bins=edges)
        cb, _ = np.histogram(b, bins=edges)
        return ca/len(a), cb/len(b)
    raise ValueError(f"Unknown distribution method: {method}")


def jsd_samples(a, b, *, method="discrete", bins=60):
    """Return the Jensen-Shannon divergence of samples a and b using method and bins."""
    pa, pb = probability_masses(a, b, method=method, bins=bins)
    return float(compute_js_divergence(pa, pb))


def collect_ising_jsd_samples(spins, J=1.0):
    """Return CPU arrays of total energy and signed magnetization for spins at coupling J."""
    if spins.ndim != 3 or spins.shape[0] == 0:
        raise ValueError('Expected nonempty [samples, L, L] configurations')
    chunks = {'energy_total': [], 'magnetization_total': []}
    for batch in spins.split(256):
        obs = compute_ising_sample_observables(batch, J)
        for key in chunks:
            chunks[key].append(obs[key].detach().cpu().numpy())
    return {key: np.concatenate(values) for key, values in chunks.items()}


def inference_jsd_curve(cat_samples, mc_samples):
    """Return energy and signed magnetization JSDs in nats by temperature for cat_samples and
    mc_samples.

    Both mappings must come from the current batch, with identical T grids.
    Only final scalar divergences need be persisted; vectors are transient.
    """
    if not cat_samples or set(cat_samples) != set(mc_samples):
        raise ValueError('JSD requires matching nonempty MC/CatFlow temperature grids')
    rows = []
    for temperature in sorted(cat_samples):
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError('Invalid JSD temperature')
        ensembles = []
        for samples in (cat_samples[temperature], mc_samples[temperature]):
            vectors = [np.asarray(samples[key], dtype=float)
                       for key in ('energy_total', 'magnetization_total')]
            if (any(x.ndim != 1 or not x.size or not np.isfinite(x).all() for x in vectors)
                    or vectors[0].shape != vectors[1].shape):
                raise ValueError('Need finite paired E/M vectors for each ensemble')
            ensembles.append(vectors)
        cat, mc = ensembles
        rows.append(dict(Temperature=float(temperature),
                         JSD_E=jsd_samples(mc[0], cat[0]),
                         JSD_M=jsd_samples(mc[1], cat[1]),
                         n_cat=len(cat[0]), n_mc=len(mc[0]), method='discrete',
                         log_base='e', magnetization_convention='signed_total',
                         energy_convention='total', JSD_status='ok'))
    return pd.DataFrame(rows)


def discover(directory, *, archive_kind=None):
    """Index archives in directory by source, size, run tag and rounded temperature, rejecting
    collisions.
    """
    files = {}
    paths = (Path(directory).rglob("*.npz") if archive_kind is not None
             else Path(directory).glob("*.npz"))
    for path in sorted(paths):
        if archive_kind is not None and path.parent.name != archive_kind:
            continue
        match = NAME.fullmatch(path.name)
        if not match:
            continue
        source, L, run, temperature = match.groups()
        key = (source, int(L), run, round(float(temperature), 6))
        if key in files:
            raise ValueError(f"Ambiguous ensemble archives: {files[key]} and {path}")
        files[key] = path
    return files


def analyze(input_dir, output_dir, *, runs=None, sizes=None, bin_counts=(30, 60, 120),
            sample_counts=(250, 500, 1000), random_seed=3407,
            validated_mc_runs=()):
    """Compare selected runs and sizes, write two figures and a table, and return the JSD rows."""
    files = discover(input_dir)
    rows = []
    missing = []
    for (source, L, run, temperature), path in sorted(files.items()):
        if (runs is not None and run not in runs) or (sizes is not None and L not in sizes):
            continue
        counterpart = "Cat" if source == "MC" else "MC"
        if (counterpart, L, run, temperature) not in files:
            missing.append(dict(Temperature=temperature, L=L, run_id=run,
                                missing_source=counterpart, available_path=str(path)))
    sample_rows = []
    archive_cache = {}
    rng = np.random.default_rng(random_seed)

    def get(path):
        """Return the validated archive at path, reading it only on the first request."""
        if path not in archive_cache:
            archive_cache[path] = read_archive(path)
        return archive_cache[path]

    for (source, L, run, rounded_T), mc_path in sorted(files.items()):
        if source != "MC" or (runs is not None and run not in runs) or (sizes is not None and L not in sizes):
            continue
        cf_path = files.get(("Cat", L, run, rounded_T))
        if cf_path is None:
            continue
        mc, cf = get(mc_path), get(cf_path)
        if not np.isclose(mc["temperature"], cf["temperature"], rtol=0, atol=1e-5):
            raise ValueError(f"Temperature mismatch: {mc_path} and {cf_path}")
        if mc["L"] != cf["L"] or mc["J"] != cf["J"]:
            raise ValueError(f"Physical metadata mismatch: {mc_path} and {cf_path}")
        for metadata_key in ('L0', 'training_delta_T', 'inference_delta_T', 'model_tag'):
            if metadata_key in mc and metadata_key in cf and mc[metadata_key] != cf[metadata_key]:
                raise ValueError(f"Experiment metadata mismatch ({metadata_key}): {mc_path} and {cf_path}")
        for observable, key in (("energy", "energy_total"), ("magnetization", "magnetization_total")):
            a, b = mc[key], cf[key]
            for count in sample_counts:
                if count <= min(len(a), len(b)):
                    ia = rng.choice(len(a), count, replace=False)
                    ib = rng.choice(len(b), count, replace=False)
                    sample_rows.append(dict(Temperature=mc["temperature"], L=L, run_id=run,
                                            observable=observable, n_per_ensemble=count,
                                            jsd=jsd_samples(a[ia], b[ib]), random_seed=random_seed))
            # Independent MC references must be separately seeded, recorded runs.
            references = []
            for (other_source, other_L, other_run, other_T), other_path in files.items():
                if other_source != "MC" or other_L != L or other_T != rounded_T or other_run == run:
                    continue
                other = get(other_path)
                if (run in validated_mc_runs and other_run in validated_mc_runs
                        and len(b) == len(a)
                        and mc["seed"] >= 0 and other["seed"] >= 0 and mc["seed"] != other["seed"]
                        and np.isclose(mc["temperature"], other["temperature"], rtol=0, atol=1e-5)
                        and mc["J"] == other["J"] and len(other[key]) == len(a)):
                    references.append((other_run, other))
            baseline = None
            if references:
                other_run, other = sorted(references, key=lambda item: item[0])[0]
                baseline = jsd_samples(a, other[key])
            for method, bins in [("discrete", None)] + [("histogram", n) for n in bin_counts]:
                rows.append(dict(
                    Temperature=mc["temperature"], L=L, run_id=run,
                    L0=mc.get('L0', ''), training_delta_T=mc.get('training_delta_T', ''),
                    inference_delta_T=mc.get('inference_delta_T', ''),
                    observable=observable, method=method, bins="" if bins is None else bins,
                    jsd_cat_mc=jsd_samples(a, b, method=method, bins=bins),
                    jsd_mc_mc=baseline if method == "discrete" else "",
                    mc_mc_run=other_run if references and method == "discrete" else "",
                    n_mc=len(a), n_cat=len(b), seed_mc=mc["seed"], seed_cat=cf["seed"],
                    uncertainty="unavailable: no validated independent repetitions",
                    mc_path=str(mc_path), cat_path=str(cf_path),
                ))
    if not rows:
        raise FileNotFoundError(f"No matching MC/CatFlow sample archives in {input_dir}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    if missing:
        with (output_dir / "missing_data.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=missing[0].keys())
            writer.writeheader()
            writer.writerows(missing)
    with (output_dir / "jsd_by_temperature.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    if sample_rows:
        with (output_dir / "sample_size_sensitivity.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=sample_rows[0].keys())
            writer.writeheader()
            writer.writerows(sample_rows)
    for observable, filename in (("energy", "energy_jsd"), ("magnetization", "magnetization_jsd")):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        curves = defaultdict(list)
        for row in rows:
            if row["observable"] == observable and row["method"] == "discrete":
                curves[(row["L"], row["run_id"])].append((row["Temperature"], row["jsd_cat_mc"]))
        for (L, run), points in sorted(curves.items()):
            points.sort()
            ax.plot(*zip(*points), marker="o", markersize=3,
                    linewidth=1.5, label=f"L={L}, {run}")
        ax.axvline(2/np.log(1+np.sqrt(2)), color="gray", linestyle="--", linewidth=1, label=r"$T_c$")
        ax.set(xlabel="T", ylabel=rf"$D_{{JS}}^{{{'E' if observable == 'energy' else 'm'}}}$")
        measured_sizes = sorted({L for L, run in curves})
        size_label = ", ".join(str(L) for L in measured_sizes)
        size_suffix = "_L" + "_L".join(str(L) for L in measured_sizes)
        training_sizes = sorted({int(row['L0']) for row in rows if row.get('L0', '') != ''})
        training_label = ', '.join(map(str, training_sizes)) if training_sizes else 'unrecorded'
        ax.set_title(f"{'Energy' if observable == 'energy' else 'Signed magnetization'} JSD; L={size_label}\nTraining L0={training_label}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / f"{filename}.pdf")
        fig.savefig(output_dir / f"{filename}.png", dpi=300)
        fig.savefig(output_dir / f"{filename}{size_suffix}.pdf")
        fig.savefig(output_dir / f"{filename}{size_suffix}.png", dpi=300)
        plt.close(fig)
    return rows


def main():
    """Parse the command-line archive selection and write the Ising divergence analysis."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--runs", nargs="+")
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--bin-counts", nargs="+", type=int, default=[30, 60, 120])
    parser.add_argument("--sample-counts", nargs="+", type=int, default=[250, 500, 1000])
    parser.add_argument("--random-seed", type=int, default=3407)
    parser.add_argument("--validated-mc-runs", nargs="+", default=[],
                        help="Runs independently validated as equilibrated, independent and held out from training; distinct seeds alone are insufficient")
    args = parser.parse_args()
    if any(n <= 0 for n in args.bin_counts + args.sample_counts):
        parser.error("bin and sample counts must be positive")
    rows = analyze(args.input_dir, args.output_dir, runs=args.runs, sizes=args.sizes,
                   bin_counts=args.bin_counts, sample_counts=args.sample_counts,
                   random_seed=args.random_seed, validated_mc_runs=args.validated_mc_runs)
    print(f"Saved {len(rows)} JSD rows to {args.output_dir}")


# Logarithmic derivatives and finite-size scaling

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


def load_observable_csv(data_dir, source, L, version, version_model, run_id, train_L,
                        training_delta_t=None, inference_delta_t=None):
    """Return the newest complete (frame, path) for the requested run settings or (None, None).

    Never join regenerated D2 values onto a different ensemble's observables.
    Compare file modification times so an overwritten main CSV supersedes old
    covariance exports. Filenames break ties deterministically.
    """
    root = Path(data_dir)
    prefix = {'MC': 'MC', 'CatFlow': 'Cat_Model'}[source]
    # run_id=None accepts a complete checkpoint tag; old callers keep their API.
    model_tag = version_model if run_id is None else f'{version_model}_{run_id}'
    tags = [f'{model_tag}_different_{version}_TrainL{train_L}']
    if training_delta_t is not None and inference_delta_t is not None:
        tags.insert(0, format_run_tag(model_tag, training_delta_t,
                                      inference_delta_t, version, train_L))
    ensemble = None
    for tag in tags:
        stem = f'Ising_Data_{prefix}_L{L}_{tag}'
        regenerated = sorted((root / 'analysis' / 'covariance').glob(f'{stem}_*.csv'), reverse=True)
        # Follow migrated paths and include new exports with the descriptive name.
        main_paths = [resolve_csv_path(root / 'observables' / f'{stem}.csv')]
        if training_delta_t is not None and inference_delta_t is not None:
            try:
                ensemble, _ = cohort_identity(model_tag, train_L, training_delta_t)
            except ValueError:
                ensemble = None  # Unidentified older cohorts retain their old names.
            if ensemble is not None:
                canonical = observable_filename(source, L, train_L, training_delta_t,
                                                ensemble, inference_delta_t, version)
                canonical_path = root / 'observables' / canonical
                if canonical_path.is_file():
                    # New and migrated files keep their original run_tag metadata.
                    header = pd.read_csv(canonical_path, nrows=1)
                    if 'run_tag' not in header or header.run_tag.eq(tag).all():
                        main_paths.append(canonical_path)
                regenerated += sorted((root / 'analysis' / 'covariance').glob(
                    f'{Path(canonical).stem}_*.csv'))
        candidates = sorted(
            (path for path in set(regenerated + main_paths) if path.is_file()),
            key=lambda path: (path.stat().st_mtime_ns, path.name), reverse=True)
        for path in candidates:
            if not path.is_file():
                continue
            frame = pd.read_csv(path)
            if path in regenerated and 'D2' not in frame:
                raise ValueError(f'Missing D2 in regenerated covariance CSV: {path}')
            expected = dict(L=L, L0=train_L, source=source, run_tag=tag,
                            model_tag=model_tag)
            if ensemble is not None:
                expected['training_ensemble_size'] = ensemble
            if training_delta_t is not None:
                expected['training_delta_T'] = training_delta_t
            if inference_delta_t is not None:
                expected['inference_delta_T'] = inference_delta_t
            for key, value in expected.items():
                if key in frame:
                    valid = (np.isclose(pd.to_numeric(frame[key], errors='coerce'), value)
                             if isinstance(value, (int, float, np.integer)) else frame[key].eq(value))
                    if not np.all(valid):
                        raise ValueError(f'Incompatible {key} in {path}')
            if ('Temperature' not in frame or frame.empty
                    or not np.isfinite(frame.Temperature).all()
                    or (frame.Temperature <= 0).any()
                    or frame.Temperature.round(6).duplicated().any()):
                raise ValueError(f'Invalid or duplicate temperatures in {path}')
            return frame, path
    return None, None


def load_moments(data_dir, sizes, versions, version_model, run_id, train_L, ks=(1, 2),
                 training_delta_t=None, inference_delta_t=None):
    """Return a table of moments and derivatives for the orders in ks and selected runs.

    Saved D2 CSVs take precedence for the whole k=2 run, without stitching
    temperatures from different sampling experiments. k=1 still needs archives.
    Compact jsd_samples archives can supply additional temperatures, including
    temperatures where no full distribution diagnostic was saved. Full archives
    take precedence for a duplicate (source, L, version, T).
    """
    rows = []
    data_dir = Path(data_dir)
    model_tag = version_model if run_id is None else f'{version_model}_{run_id}'
    for source, prefix in (("MC", "MC"), ("CatFlow", "Cat")):
        for L in sizes:
            for version in versions:
                csv_frame, csv_path = load_observable_csv(
                    data_dir, source, L, version, version_model, run_id, train_L,
                    training_delta_t, inference_delta_t)
                csv_d2 = csv_frame is not None and 'D2' in csv_frame and 2 in ks
                if csv_d2:
                    for record in csv_frame.to_dict('records'):
                        covariance = float(record['D2'])
                        if record.get('D2_status', 'ok') != 'ok':
                            covariance = np.nan
                        rows.append(dict(source=source, L=L, version=version,
                                         T=round(float(record['Temperature']), 6), k=2,
                                         moment=float(record.get('m2_mean', np.nan)),
                                         covariance=covariance, input_path=str(csv_path),
                                         input_format='D2_csv'))
                tag = f"{model_tag}_different_{version}_TrainL{train_L}"
                if training_delta_t is not None and inference_delta_t is not None:
                    new_tag = format_run_tag(model_tag, training_delta_t,
                                             inference_delta_t, version, train_L)
                    if any(any((data_dir / folder).glob(f'Ising_{prefix}_L{L}_{new_tag}_T*.npz'))
                           for folder in ('distributions', 'jsd_samples')):
                        tag = new_tag
                seen = set()
                for directory in ("distributions", "jsd_samples"):
                    for path in sorted((data_dir / directory).glob(f"Ising_{prefix}_L{L}_{tag}_T*.npz")):
                        with np.load(path, allow_pickle=False) as data:
                            temperature = float(data['temperature'])
                            if (int(data['L']) != L or not np.isfinite(temperature) or temperature <= 0
                                    or float(data['J']) != 1):
                                raise ValueError(f"Incompatible square Ising metadata: {path}")
                            temperature = round(temperature, 6)
                            if temperature in seen:
                                continue
                            seen.add(temperature)
                            energy = data['energy_total']
                            m = (data['magnetization_per_spin'] if 'magnetization_per_spin' in data
                                 else data['magnetization_total'] / L**2)
                            for k in ks:
                                if k == 2 and csv_d2:
                                    continue
                                mean, covariance = sample_moments(energy, m, k)
                                rows.append(dict(source=source, L=L, version=version, T=temperature,
                                                 k=k, moment=mean, covariance=covariance,
                                                 input_path=str(path), input_format='NPZ'))
    return pd.DataFrame(rows, columns=['source', 'L', 'version', 'T', 'k', 'moment', 'covariance',
                                       'input_path', 'input_format'])


def derivative_curves(moments):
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


def fit_derivative_peaks(curves, window=None, min_points=5):
    """Fit derivative maxima from curves within window and return the peak and exponent tables.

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


# Shared peak extraction, shift fitting and jackknife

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


def finite_size_tc_errors(data_root, cohorts, versions, *, L=32, train_L=32,
                          inference_delta_t=.01, peak_window=None):
    """Return grouped and per-run tables of finite-size peak temperature errors relative to MC.

    Each cohort specifies training_delta_T, training_ensemble_size and optional
    revision/model_tag. Legacy model tags require explicit configuration; the
    caller is responsible for documenting historical ensemble-count provenance.
    No training-grid MC or exact infinite-size Tc is substituted for test MC.
    Returns one summary row per cohort and one audit row per requested repeat.
    """
    if __package__:
        from .checkpoint_naming import checkpoint_filename
    else:
        from checkpoint_naming import checkpoint_filename

    versions = tuple(versions)
    if not versions or len(set(versions)) != len(versions):
        raise ValueError('Require nonempty unique repeat versions')
    summaries, records, seen = [], [], set()
    for cohort in cohorts:
        delta = cohort['training_delta_T']
        ensemble = cohort['training_ensemble_size']
        revision = cohort.get('revision')
        canonical = Path(checkpoint_filename(train_L, ensemble, delta, revision)).stem
        model_tag = cohort.get('model_tag') or canonical
        key = (ensemble, delta)
        if key in seen:
            raise ValueError('Select only one model revision/tag per ensemble and delta T')
        seen.add(key)
        root = dataset_directory(data_root, model_tag, train_L, training_delta_t=delta)
        base = dict(training_delta_T=delta, training_ensemble_size=ensemble,
                    checkpoint_revision=revision, model_tag=model_tag, L=L, L0=train_L,
                    inference_delta_T=inference_delta_t,
                    ensemble_count_basis=cohort.get('ensemble_count_basis', 'checkpoint_name'),
                    dataset_dir=str(root))
        current = []
        for version in versions:
            row = dict(base, version=version, status='missing_pair',
                       Tc_MC=np.nan, Tc_CatFlow=np.nan, relative_error=np.nan,
                       MC_peak_status='', CatFlow_peak_status='', MC_path='', CatFlow_path='')
            frames = {}
            for source in ('MC', 'CatFlow'):
                frame, path = load_observable_csv(root, source, L, version, model_tag, None,
                                                 train_L, delta, inference_delta_t)
                row[f'{source}_path'] = str(path) if path is not None else ''
                if frame is not None:
                    if ('training_ensemble_size' in frame
                            and not frame.training_ensemble_size.eq(ensemble).all()):
                        raise ValueError(f'Incompatible training ensemble count in {path}')
                    frames[source] = frame.sort_values('Temperature')
            if len(frames) == 2:
                t_cat = frames['CatFlow'].Temperature.to_numpy(float)
                t_mc = frames['MC'].Temperature.to_numpy(float)
                if t_cat.shape != t_mc.shape or not np.allclose(t_cat, t_mc, rtol=0, atol=1e-7):
                    row['status'] = 'temperature_grid_mismatch'
                elif any('Susceptibility' not in f or not np.isfinite(f.Susceptibility).all()
                         for f in frames.values()):
                    row['status'] = 'invalid_susceptibility'
                else:
                    for source, frame in frames.items():
                        # Reuse the FSS three-point quadratic estimator per repeat.
                        peak = peak_temperatures(frame.assign(L=L, version=version),
                                                 'Susceptibility', peak_window).iloc[0]
                        row[f'{source}_peak_status'] = peak.peak_status
                        row[f'Tc_{source}'] = peak.T_peak
                    if all(row[f'{s}_peak_status'] == 'quadratic' for s in frames):
                        row['relative_error'] = abs(row['Tc_CatFlow'] - row['Tc_MC']) / row['Tc_MC']
                        row['status'] = 'ok'
                    else:
                        row['status'] = 'unresolved_peak'
            records.append(row)
            current.append(row)
        valid = pd.DataFrame(current).query("status == 'ok'")
        summaries.append(dict(base, n_requested=len(versions), n_pairs=len(valid),
                              Tc_MC_mean=valid.Tc_MC.mean(), Tc_CatFlow_mean=valid.Tc_CatFlow.mean(),
                              relative_error_mean=valid.relative_error.mean(),
                              relative_error_sem=valid.relative_error.sem(),
                              status='ok' if len(valid) else 'no_valid_pairs'))
    return pd.DataFrame(summaries), pd.DataFrame(records)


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


def get_peak_heights(data, column, peak_window=None):
    """Return the peak table for column in data with heights measured within peak_window."""
    peaks = peak_temperatures(data, column, peak_window)
    heights = []
    for row in peaks.itertuples(index=False):
        curve = data.loc[data.L == row.L].groupby('Temperature')[column].mean().dropna().sort_index()
        if peak_window is not None:
            curve = curve.loc[(curve.index >= peak_window[0]) & (curve.index <= peak_window[1])]
        height = np.nan
        if np.isfinite(row.T_peak):
            T, y = curve.index.to_numpy(float), curve.to_numpy(float)
            i = int(np.argmax(y))
            height = y[i]
            if row.peak_status == 'quadratic':
                coeff = np.polyfit(T[i-1:i+2] - T[i], y[i-1:i+2], 2)
                height = np.polyval(coeff, row.T_peak - T[i])
        heights.append(height)
    return peaks.assign(peak_height=heights)


def fit_power_law(sizes, values, log_y=True):
    """Fit values against log sizes, taking log values if log_y is set, and return fit
    statistics.
    """
    sizes, values = np.asarray(sizes, float), np.asarray(values, float)
    valid = np.isfinite(values) & (values > 0)
    sizes, values = sizes[valid], values[valid]
    result = dict(L=sizes, values=values, slope=np.nan, intercept=np.nan,
                  slope_se=np.nan, r2=np.nan, status='insufficient_sizes')
    if len(sizes) >= 3:
        fit = linregress(np.log(sizes), np.log(values) if log_y else values)
        result.update(slope=fit.slope, intercept=fit.intercept,
                      slope_se=fit.stderr, r2=fit.rvalue**2, status='ok')
    return result


def validate_model_tag(model_tag, training_delta_t, train_size):
    """Raise an error if model_tag conflicts with training_delta_t or train_size."""
    if (training_delta_t is None or not np.isfinite(training_delta_t) or training_delta_t <= 0
            or not isinstance(train_size, (int, np.integer)) or train_size <= 0):
        raise ValueError('Require positive training spacing and positive L0')
    if re.fullmatch(r'T\d+(?:\.\d+)?(?:_\d+)?', model_tag):
        return
    match = re.fullmatch(
        r'Ising_L([1-9]\d*)_ens([1-9]\d*)_dT(\d+(?:\.\d+)?)(?:_v([1-9]\d*))?',
        model_tag)
    if (match is None or int(match[1]) != train_size
            or float(match[3]) != float(training_delta_t)):
        raise ValueError('Model tag must match the checkpoint training L and delta T')


def format_training_tag(model_tag, training_delta_t, train_size):
    """Return the training tag for model_tag, training_delta_t and train_size."""
    validate_model_tag(model_tag, training_delta_t, train_size)
    return f'{model_tag}_dTtrain{training_delta_t:g}_TrainL{train_size}'


def format_run_tag(model_tag, training_delta_t, inference_delta_t, version, train_size):
    """Return a run tag encoding the model, training size, version and both temperature
    spacings.
    """
    format_training_tag(model_tag, training_delta_t, train_size)
    if (not np.isfinite(inference_delta_t) or inference_delta_t <= 0
            or not re.fullmatch(r'[A-Za-z0-9_]+', str(version))):
        raise ValueError('Require a positive inference spacing and a valid run version')
    return (f'{model_tag}_dTtrain{training_delta_t:g}_dTeval{inference_delta_t:g}'
            f'_different_{version}_TrainL{train_size}')


def diagnostic_temperature_points(low, high):
    """Return a mapping of low, exact Ising critical and high temperatures."""
    tc = 2 / np.log(1 + np.sqrt(2))
    if not np.isfinite([low, high]).all() or not 0 < low < tc < high:
        raise ValueError('Require 0 < low < square-Ising Tc < high')
    return {'TL': float(low), 'Tc': float(tc), 'TH': float(high)}


def diagnostic_phase(temperature, targets):
    """Return the phase in targets matching temperature, or None outside the diagnostic grid."""
    if set(targets) != {'TL', 'Tc', 'TH'}:
        raise ValueError('Use the three diagnostic targets TL, Tc, TH')
    matches = [phase for phase, target in targets.items()
               if np.float32(temperature) == np.float32(target)]
    if len(matches) > 1:
        raise ValueError('Diagnostic temperatures are indistinguishably close')
    return matches[0] if matches else None


def dataset_directory(data_root, model_tag, train_size, *, training_delta_t=None):
    """Return the dataset directory for the requested model, training size and spacing.

    Training delta T is an independent setting: model labels may disagree with
    the actual training grid. New experiments must supply the actual spacing.
    This function does not create directories or mix unconfirmed legacy L0s.
    """
    root = Path(data_root)
    # New checkpoint identities have their own cohorts. Never map them to a
    # legacy label whose ensemble count or checkpoint revision is unspecified.
    if model_tag.startswith('Ising_'):
        validate_model_tag(model_tag, training_delta_t, train_size)
        return root / f'delta_T_{training_delta_t:g}' / f'L0_{train_size}' / f'model_{model_tag}'
    registry = root / 'catalog' / 'experiments.csv'
    if registry.is_file():
        with registry.open(newline='') as stream:
            matches = [row for row in csv.DictReader(stream)
                       if row['model_tag'] == model_tag and row['L0'] == str(train_size)]
        if training_delta_t is not None:
            catalog_matches = matches
            matches = [row for row in matches if row['training_delta_T'] != 'unknown'
                       and np.isclose(float(row['training_delta_T']), training_delta_t)]
            if catalog_matches and not matches:
                raise ValueError('training_delta_t disagrees with the catalog for this model and L0')
        if len(matches) == 1:
            return resolve_dataset_path(root / matches[0]['dataset_dir'])
        if len(matches) > 1:
            raise ValueError('Multiple datasets match; specify training_delta_t')
    if training_delta_t is None or not np.isfinite(training_delta_t) or training_delta_t <= 0:
        raise ValueError('For a new dataset, provide the actual positive training_delta_t')
    if not isinstance(train_size, (int, np.integer)) or train_size <= 0:
        raise ValueError('Require a positive training lattice size')
    if not re.fullmatch(r'T\d+(?:\.\d+)?(?:_\d+)?', model_tag):
        raise ValueError('Use a model tag such as T0.05_1')
    return resolve_dataset_path(root / f'delta_T_{training_delta_t:g}' / f'L0_{train_size}' / f'model_{model_tag}')


if __name__ == "__main__":
    main()
