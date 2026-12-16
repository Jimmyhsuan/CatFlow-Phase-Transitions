"""CSV names describe data; checkpoint identities stay in cohort directories.

Versions are unique within a cohort. Different checkpoint revisions / historical
runs must keep separate directories even when their descriptive names coincide.
"""
import csv
import json
import re
from decimal import Decimal
from pathlib import Path


def _positive_int(value, name):
    """Return value as a positive integer, using name to identify invalid input."""
    if isinstance(value, bool) or int(value) != value or value <= 0:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _spacing(value):
    """Return the validated temperature spacing value as a normalized decimal string."""
    number = Decimal(str(value))
    if not number.is_finite() or number <= 0:
        raise ValueError('Temperature spacing must be finite and positive')
    return format(number.normalize(), 'f')


def observable_filename(source, L, train_L, training_delta_t, ensemble_size,
                        inference_delta_t, version):
    """Return the Ising observables CSV name for the source, lattice, training settings and
    run.
    """
    if source not in ('CatFlow', 'MC'):
        raise ValueError('source must be CatFlow or MC')
    if not re.fullmatch(r'[A-Za-z0-9_]+', str(version)):
        raise ValueError('Invalid data version')
    return (f'Ising_{source}_L{_positive_int(L, "L")}'
            f'_TrainL{_positive_int(train_L, "train_L")}'
            f'_dTtrain{_spacing(training_delta_t)}'
            f'_ens{_positive_int(ensemble_size, "ensemble_size")}'
            f'_dTeval{_spacing(inference_delta_t)}_v{version}.csv')


def training_filename(train_L, training_delta_t, ensemble_size):
    """Return the training CSV name for train_L, training_delta_t and ensemble_size."""
    return (f'Ising_Train_MC_TrainL{_positive_int(train_L, "train_L")}'
            f'_dTtrain{_spacing(training_delta_t)}'
            f'_ens{_positive_int(ensemble_size, "ensemble_size")}.csv')


def cohort_identity(model_tag, train_L, training_delta_t):
    """Return the ensemble count and its evidence from training records or a checkpoint name."""
    match = re.fullmatch(r'Ising_L(\d+)_ens(\d+)_dT([\d.]+)(?:_v\d+)?', model_tag)
    if match:
        if int(match[1]) != train_L or Decimal(match[3]) != Decimal(str(training_delta_t)):
            raise ValueError('Checkpoint identity disagrees with training parameters')
        return int(match[2]), 'checkpoint_name'
    for row in _cohort_renames(Path(__file__).parent / 'catflow_2dising_data'):
        if (row['metadata_model_tag'] == model_tag and row['train_L'] == train_L
                and Decimal(str(row['training_delta_T'])) == Decimal(str(training_delta_t))):
            return row['ensemble_size'], row['ensemble_count_basis']
    # Explicit historical correspondences, as recorded by the checkpoint rename
    # manifest and the existing finite-size analysis configuration in this repo.
    manifest = Path(__file__).parent / 'model_weight' / 'rename_manifest.json'
    if manifest.is_file():
        old = f'catflow_model_UNET3_L{train_L}_{model_tag}_dTtrain{training_delta_t:g}_TrainL{train_L}.pth'
        old_new = f'catflow_model_UNET3_L{train_L}_new_{model_tag}.pth'
        for row in json.loads(manifest.read_text())['files']:
            if row['old_name'] in (old, old_new):
                identity = re.fullmatch(r'Ising_L(\d+)_ens(\d+)_dT([\d.]+)(?:_v\d+)?\.pth', row['new_name'])
                if identity and Decimal(identity[3]) == Decimal(str(training_delta_t)):
                    return int(identity[2]), row['ensemble_count_basis']
    if (model_tag == 'T0.05_2' and train_L == 32
            and training_delta_t == .1):
        return 6450, 'historical_inferred:existing_tc_error_configuration'
    raise ValueError(f'Unknown historical ensemble count: {model_tag}, L0={train_L}, dT={training_delta_t}')


def _cohort_renames(data_root):
    """Return recorded cohort renames under data_root or an empty list when no manifest exists."""
    manifest = Path(data_root) / 'catalog' / 'cohort_rename_manifest.json'
    return json.loads(manifest.read_text())['cohorts'] if manifest.is_file() else []


def resolve_dataset_path(path):
    """Return the migrated dataset path with the original suffix, or path if unchanged."""
    path = Path(path)
    for root in path.parents:
        for row in _cohort_renames(root):
            try:
                suffix = path.relative_to(root / row['old_path'])
            except ValueError:
                continue
            return root / row['new_path'] / suffix
    return path


def resolve_csv_path(path):
    """Return the current CSV location for path using the recorded rename map."""
    path = Path(path)
    if path.is_file():
        return path
    for root in path.parents:
        manifest = root / 'catalog' / 'csv_rename_manifest.csv'
        if manifest.is_file():
            relative = path.relative_to(root).as_posix()
            with manifest.open(newline='') as stream:
                for row in csv.DictReader(stream):
                    if row['old_path'] == relative:
                        return resolve_dataset_path(root / row['new_path'])
            break
    return resolve_dataset_path(path)


def select_csv_dataset(data_root, train_L, training_delta_t, ensemble_size,
                       origin='historical', revision=None):
    """Return the dataset directory and model tag matching the training settings, origin and
    revision.
    """
    root = Path(data_root) / f'delta_T_{_spacing(training_delta_t)}' / f'L0_{train_L}'
    if origin not in ('historical', 'checkpoint'):
        raise ValueError('origin must be historical or checkpoint')
    if origin == 'checkpoint':
        suffix = '' if revision is None else f'_v{_positive_int(revision, "revision")}'
        tag = f'Ising_L{train_L}_ens{ensemble_size}_dT{_spacing(training_delta_t)}{suffix}'
        return root / f'model_{tag}', tag
    matches = []
    # Directory names describe the cohort. Keep the original metadata tag for
    # validation of unchanged CSV/NPZ records, rather than rewriting provenance.
    for row in _cohort_renames(data_root):
        if (row['train_L'] == train_L and row['ensemble_size'] == ensemble_size
                and Decimal(str(row['training_delta_T'])) == Decimal(str(training_delta_t))):
            directory = Path(data_root) / row['new_path']
            if directory.is_dir():
                matches.append((directory, row['metadata_model_tag']))
    for directory in sorted(root.glob('model_T*')):
        tag = directory.name[len('model_'):]
        try:
            count, basis = cohort_identity(tag, train_L, training_delta_t)
        except ValueError:
            continue
        if count == ensemble_size:
            matches.append((directory, tag))
    if len(matches) != 1:
        raise ValueError(f'Expected one historical cohort, found {len(matches)}: {matches}')
    if revision is not None:
        raise ValueError('Historical cohorts do not encode checkpoint revisions; use origin=checkpoint')
    return matches[0]


def observable_filename_for_run(source, L, run_tag, ensemble_size=None):
    """Return the public CSV name for source, size L, run_tag and ensemble_size."""
    match = re.fullmatch(r'(.+)_dTtrain([\d.]+)_dTeval([\d.]+)_different_([A-Za-z0-9_]+)_TrainL(\d+)', run_tag)
    if not match:
        raise ValueError(f'Expected an explicit training / inference run tag: {run_tag}')
    model, dtrain, deval, version, train_L = match.groups()
    if ensemble_size is None:
        ensemble, _ = cohort_identity(model, int(train_L), float(dtrain))
    else:
        ensemble = _positive_int(ensemble_size, 'ensemble_size')
        if model.startswith('Ising_'):
            expected, _ = cohort_identity(model, int(train_L), float(dtrain))
            if ensemble != expected:
                raise ValueError('Training ensemble count disagrees with checkpoint')
    return observable_filename(source, L, int(train_L), float(dtrain), ensemble,
                               float(deval), version)
