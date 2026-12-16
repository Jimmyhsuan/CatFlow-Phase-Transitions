"""Potts checkpoint names: q, training lattice, MC samples/T and spacing."""

from pathlib import Path
import math
import hashlib
import json


def checkpoint_filename(q, train_size, ensemble_size, delta_t, revision=None):
    """Return the Potts checkpoint name for q, the training settings and the model revision."""
    for name, value in (("q", q), ("train_size", train_size),
                        ("ensemble_size", ensemble_size)):
        if isinstance(value, bool) or int(value) != value or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if q < 2:
        raise ValueError("q must be at least 2")
    if not math.isfinite(delta_t) or delta_t <= 0:
        raise ValueError("delta_t must be finite and positive")
    suffix = ""
    if revision is not None:
        if isinstance(revision, bool) or int(revision) != revision or revision <= 0:
            raise ValueError("revision must be a positive integer or None")
        suffix = f"_v{int(revision)}"
    return (f"Potts_q{int(q)}_L{int(train_size)}_ens{int(ensemble_size)}_"
            f"dT{delta_t:.10g}{suffix}.pth")


def resolve_checkpoint(directory, q, train_size, ensemble_size, delta_t, revision=None):
    """Return the matching checkpoint path in directory for q, the training settings and
    revision.
    """
    path = Path(directory) / checkpoint_filename(q, train_size, ensemble_size, delta_t, revision)
    if not path.is_file():
        alternatives = sorted(path.parent.glob(path.stem + "_v*.pth")) if revision is None else []
        hint = (" Set training_checkpoint_revision explicitly. Available: "
                + ", ".join(p.name for p in alternatives)) if alternatives else ""
        raise FileNotFoundError(f"Checkpoint missing: {path.resolve()}.{hint}")
    return path


def resolve_recorded_checkpoint(path):
    """Return the hash-verified replacement for a renamed checkpoint or keep the recorded path."""
    path = Path(path)
    if path.is_file():
        return path
    manifest = path.parent / "rename_manifest.json"
    if manifest.is_file():
        for record in json.loads(manifest.read_text())["files"]:
            if record["old_name"] == path.name:
                renamed = path.parent / record["new_name"]
                if hashlib.sha256(renamed.read_bytes()).hexdigest() != record["sha256"]:
                    raise ValueError(f"Renamed checkpoint hash mismatch: {renamed}")
                return renamed
    return path
