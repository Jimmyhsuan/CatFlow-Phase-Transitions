"""Shared checkpoint names for Ising training and inference.

``ensemble_size`` counts original MC configurations per temperature.
"""

from decimal import Decimal
from pathlib import Path


def checkpoint_filename(train_size, ensemble_size, delta_t, revision=None):
    """Return the checkpoint name for the training size, ensemble size, spacing and revision."""
    for name, value in (("train_size", train_size), ("ensemble_size", ensemble_size)):
        if isinstance(value, bool) or int(value) != value or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    spacing = Decimal(str(delta_t))
    if not spacing.is_finite() or spacing <= 0:
        raise ValueError("delta_t must be finite and positive")
    suffix = ""
    if revision is not None:
        if isinstance(revision, bool) or int(revision) != revision or revision <= 0:
            raise ValueError("revision must be a positive integer or None")
        suffix = f"_v{int(revision)}"
    return (f"Ising_L{int(train_size)}_ens{int(ensemble_size)}_"
            f"dT{format(spacing.normalize(), 'f')}{suffix}.pth")


def resolve_checkpoint(directory, train_size, ensemble_size, delta_t, revision=None):
    """Return the exact checkpoint path in directory for the requested training settings and
    revision.
    """
    directory = Path(directory)
    path = directory / checkpoint_filename(train_size, ensemble_size, delta_t, revision)
    if not path.is_file():
        alternatives = sorted(directory.glob(path.stem + "_v*.pth")) if revision is None else []
        hint = ""
        if alternatives:
            hint = (" Set training_checkpoint_revision explicitly. Available: "
                    + ", ".join(p.name for p in alternatives))
        raise FileNotFoundError(f"Checkpoint missing: {path.resolve()}.{hint}")
    return path
