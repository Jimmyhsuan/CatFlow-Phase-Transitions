"""Independent controller tests. Never run a research notebook here."""
import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.catflow_workflow.__main__ import main
from src.catflow_workflow.catalog import plan
from src.catflow_workflow.runner import preflight, run
from tools.package import NOTEBOOKS


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.jobs = plan("training")

    def prepare(self, job, *cells):
        path = self.root / job.notebook
        config = self.root / job.settings
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text("{}", encoding="utf-8")
        body = [{"cell_type": "markdown", "source": ["untouched text"]}]
        body.extend({"cell_type": "code", "source": [source]} for source in cells)
        path.write_text(json.dumps({"nbformat": 4, "cells": body}), encoding="utf-8")
        return path

    def test_catalog_uses_packaged_notebooks(self):
        self.assertEqual([job.notebook.as_posix() for job in plan()], list(NOTEBOOKS))
        self.assertEqual([job.notebook.stem for job in plan("all", "potts")],
                         ["potts_training", "potts_inference", "CatFlow_paper_results"])
        self.assertEqual([job.settings.as_posix() for job in plan("inference", "ising")],
                         ["inference/configs/ising.json"])

    def test_no_silent_plot_filter(self):
        self.assertRaises(ValueError, plan, "plotting", "ising")
        self.assertRaises(ValueError, plan, "unknown")
        self.assertRaises(ValueError, plan, "training", "invalid")

    def test_plan_only_checks_shipped_inputs(self):
        stream = io.StringIO()
        with patch("subprocess.run") as execute, redirect_stdout(stream):
            main(["plan"])
        execute.assert_not_called()
        for notebook in NOTEBOOKS:
            self.assertIn(notebook, stream.getvalue())

    def test_bad_last_settings_prevent_first_launch(self):
        for job in self.jobs:
            self.prepare(job, "pass")
        (self.root / self.jobs[-1].settings).write_text("[]", encoding="utf-8")
        with patch("subprocess.run") as execute:
            self.assertRaises(ValueError, run, self.jobs, self.root)
            execute.assert_not_called()

    def test_preflight_checks_code_without_side_effects(self):
        first, second = self.jobs
        self.prepare(first, "raise AssertionError('executed during preflight')")
        self.prepare(second, "if")
        with self.assertRaises(SyntaxError) as raised:
            preflight(self.jobs, self.root)
        self.assertIn("potts_training.ipynb cell 1", raised.exception.filename)

    def test_empty_notebook_is_rejected(self):
        self.prepare(self.jobs[0])
        self.assertRaises(ValueError, preflight, self.jobs[:1], self.root)

    def test_subprocess_failure_stops_sequence(self):
        for job in self.jobs:
            self.prepare(job, "pass")
        error = subprocess.CalledProcessError(7, ["python", "fixture"])
        with patch("subprocess.run", side_effect=error) as execute, redirect_stdout(io.StringIO()):
            with self.assertRaises(subprocess.CalledProcessError):
                run(self.jobs, self.root)
            self.assertEqual(execute.call_count, 1)
            self.assertTrue(execute.call_args.kwargs["check"])
            self.assertEqual(execute.call_args.args[0][0], sys.executable)

    def test_each_notebook_has_private_modules_but_cells_share_state(self):
        cwd = Path.cwd()
        originals = {}
        for job in self.jobs:
            name = job.notebook.stem
            book = self.prepare(job,
                                "from pathlib import Path\nimport os, sys\n"
                                "assert 'previous' not in sys.modules\n"
                                "sys.modules['previous'] = sys\n"
                                "value = Path.cwd().name",
                                f"Path('{name}.txt').write_text(value, encoding='utf-8')\n"
                                "os.chdir('..')")
            originals[book] = book.read_bytes()
        with redirect_stdout(io.StringIO()):
            run(self.jobs, self.root)
        self.assertEqual(Path.cwd(), cwd)
        for book, original in originals.items():
            self.assertEqual(book.read_bytes(), original)
            self.assertEqual(book.with_suffix(".txt").read_text(encoding="utf-8"), "training")


if __name__ == "__main__":
    unittest.main()
