"""Select original notebooks in release order without importing a model."""
from dataclasses import dataclass
from pathlib import Path

from tools import package

ROOT = Path(__file__).resolve().parents[2]
if package.ROOT != ROOT:
    raise ImportError("Expected tools/package.py from the current CatFlow project")

STAGES = (*package.JOBS, "plotting")
MODELS = package.MODELS


@dataclass(frozen=True)
class Job:
    """Identify one training, inference or plotting notebook."""
    notebook: Path

    @property
    def settings(self) -> Path:
        """Return the plotting filters or the settings path for a legacy notebook."""
        folder = self.notebook.parent
        if folder.name == "plotting":
            return folder / "plotting_config.py"
        family = self.notebook.stem.removesuffix("_" + folder.name)
        return folder / "configs" / (family + ".json")


def plan(stage: str = "all", model: str = "both") -> tuple[Job, ...]:
    """Return the ordered notebook jobs for the requested stage and model.

    The shared plotting notebook always follows plotting_config.py.
    """
    if stage not in ("all", *STAGES) or model not in ("both", *MODELS):
        raise ValueError(f"Unknown stage or model: {stage}, {model}")
    if stage == "plotting" and model != "both":
        raise ValueError("Select models for plotting in plotting/plotting_config.py")
    jobs = []
    for entry in package.NOTEBOOKS:
        book = Path(entry)
        step = book.parent.name
        if stage != "all" and step != stage:
            continue
        if step != "plotting":
            family = book.stem.removesuffix("_" + step)
            if family not in MODELS:
                raise ValueError(f"Unknown model in {entry}")
            if model != "both" and family != model:
                continue
        jobs.append(Job(book))
    if not jobs:
        raise ValueError("No registered notebooks for this selection")
    return tuple(jobs)
