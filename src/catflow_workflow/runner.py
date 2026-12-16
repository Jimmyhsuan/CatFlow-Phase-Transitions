"""Preflight the whole selection before starting the first notebook."""
import json
from pathlib import Path
import subprocess
import sys

from ._notebook import code_cells
from .catalog import Job, ROOT


def preflight(jobs: tuple[Job, ...], root: Path = ROOT) -> None:
    """Check inputs and compile job cells under root without running the scientific analysis."""
    for job in jobs:
        book = root / job.notebook
        if not tuple(code_cells(book)):
            raise ValueError(f"No code cells in {book}")
        if job.notebook.parent.name == "plotting":
            filters = root / job.settings
            compile(filters.read_text(encoding="utf-8"), str(filters), "exec", dont_inherit=True)
            continue

        cells = json.loads(book.read_text(encoding="utf-8"))["cells"]
        if any("parameters" in c.get("metadata", {}).get("tags", [])
               for c in cells if c["cell_type"] == "code"):
            continue
        # Earlier notebooks read an external JSON object instead of an inline cell.
        settings = root / job.settings
        if not isinstance(json.loads(settings.read_text(encoding="utf-8")), dict):
            raise ValueError(f"Expected a JSON object in {settings}")


def run(jobs: tuple[Job, ...], root: Path = ROOT) -> None:
    """Run jobs under root in separate processes with their respective notebook settings."""
    root = root.resolve()
    preflight(jobs, root)
    worker = Path(__file__).with_name("_notebook.py").resolve()
    for index, job in enumerate(jobs, 1):
        book = root / job.notebook
        print(f"[{index}/{len(jobs)}] {job.notebook}", flush=True)
        subprocess.run([sys.executable, str(worker), str(book)], cwd=book.parent, check=True)
