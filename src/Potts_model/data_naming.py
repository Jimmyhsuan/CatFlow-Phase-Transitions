"""Ising-style public CSV names for new Potts inference cohorts."""
from decimal import Decimal


def observable_filename(source, L, q, metadata):
    """Return the Potts observables CSV name for source, L, q and the run metadata."""
    if source not in ('MC', 'CatFlow'):
        raise ValueError('source must be MC or CatFlow')
    def spacing(value):
        """Return the validated spacing value as a normalized decimal string."""
        number = Decimal(f'{float(value):.10g}')
        if not number.is_finite() or number <= 0:
            raise ValueError('Require positive finite temperature spacing')
        return format(number.normalize(), 'f')
    return (f'Potts_{source}_L{int(L)}_TrainL{int(metadata["L0"])}'
            f'_dTtrain{spacing(metadata["training_delta_T"])}'
            f'_ens{int(metadata["training_ensemble_size"])}'
            f'_dTeval{spacing(metadata["inference_delta_T"])}'
            f'_v{int(metadata["version"])}_q{int(q)}.csv')


def scan_filename(source, L, q, metadata):
    """Return the current or legacy scan filename for source, L, q and the run metadata."""
    if metadata.get('output_format') == 'ising':
        return observable_filename(source, L, q, metadata)
    prefix = 'Cat' if source == 'CatFlow' else 'MC'
    return f'Potts_Data_{prefix}_Model_L{L}_{metadata["run_tag"]}_q{q}.csv'
