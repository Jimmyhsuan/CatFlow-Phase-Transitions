"""Checkpoint identity must isolate output cohorts without breaking legacy reads."""

import tempfile
import unittest
import ast
import contextlib
import io
import json
import os
import sys
from unittest.mock import patch
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import Ising_model.analysis_functions as analysis_io

from Ising_model.checkpoint_naming import checkpoint_filename, resolve_checkpoint
from Ising_model.analysis_functions import (
    dataset_directory, format_run_tag, load_observable_csv, load_moments,
)


class TestCheckpointIdentity(unittest.TestCase):
    def test_notebook_refreshes_cached_functions_before_resolving_output(self):
        root = Path(__file__).resolve().parents[1]
        for name, boundary in (
            ('inference/ising_inference.ipynb', 'summary_rows = []'),
        ):
            cells = json.loads((root / name).read_text())['cells']
            source = next(''.join(c['source']) for c in cells if boundary in ''.join(c['source']))
            refresh = source.split(boundary)[0]

            def stale(*args, **kwargs):
                raise ValueError('Use a model tag such as T0.05_1')

            scope = dict(Path=Path, dataset_directory=stale, format_run_tag=stale)
            with self.subTest(name=name), patch.dict(sys.modules, {'analysis_functions': analysis_io}), \
                    patch.object(analysis_io, 'dataset_directory', stale), \
                    contextlib.redirect_stdout(io.StringIO()):
                exec(refresh, scope)
                result = scope['dataset_directory']('/unused', 'Ising_L32_ens6450_dT0.05',
                                                    32, training_delta_t=.05)
                self.assertEqual(result.name, 'model_Ising_L32_ens6450_dT0.05')
                self.assertIn('Ising_L32_ens6450_dT0.05', scope['format_run_tag'](
                    'Ising_L32_ens6450_dT0.05', .05, .01, 21, 32))

    def test_notebook_batch_uses_each_resolved_checkpoint_identity(self):
        notebook_path = Path(__file__).resolve().parents[1] / 'inference' / 'ising_inference.ipynb'
        cells = json.loads(notebook_path.read_text())['cells']
        helpers = ast.parse(''.join(cells[5]['source']))
        save_function = next(node for node in helpers.body
                             if isinstance(node, ast.FunctionDef) and node.name == 'save_observables_with_d2')
        for per_size in (False, True):
            with self.subTest(per_size=per_size), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / 'model_weight').mkdir()
                for L in (16, 32):
                    (root / 'model_weight' / checkpoint_filename(L, 6450, .05)).touch()
                loaded = []
                scope = dict(Path=Path, os=os, np=np, pd=pd, datetime=datetime,
                             timezone=timezone, uuid4=uuid4, ISING_DIR=root, CHECKPOINT_DIR=root/'model_weight',
                             data_root=root / 'data', training_ensemble_size=6450,
                             training_delta_T=.05, training_checkpoint_revision=None,
                             L_load=32, L_list=[16, 32], load_model_for_each_L=per_size,
                             version_indices=[21], base_seed=3407, precision=.01,
                             temperature_values=[1.5, 2.269, 3.],
                             diagnostic_temperatures=dict(TL=1.5, Tc=2.269, TH=3.),
                             overwrite_existing=False, regenerate_sample_archives=False,
                             save_jsd_curve=False, save_chi_peak_diagnostic=False,
                             resolve_checkpoint=resolve_checkpoint, dataset_directory=dataset_directory,
                             format_run_tag=format_run_tag, set_all_seeds=lambda seed: None,
                             load_catflow_model=lambda path: loaded.append(path) or object(),
                             cleanup=lambda: None)
                exec(compile(ast.Module(body=[save_function], type_ignores=[]), str(notebook_path), 'exec'), scope)

                def generate(source):
                    prefix = 'MC' if source == 'MC' else 'Cat_Model'
                    path = Path(scope['save_dir']) / 'observables' / (
                        f"Ising_Data_{prefix}_L{scope['L_pre']}_{scope['version_data']}.csv")
                    frame = pd.DataFrame(dict(Temperature=[1.5, 3.], D2=[2., 3.]))
                    frame.attrs['observables_path'] = str(scope['save_observables_with_d2'](frame, path, source))
                    frame.attrs['diagnostic_temperatures_path'] = ''
                    return frame

                scope.update(run_catflow_once=lambda model, tag: generate('CatFlow'),
                             run_mc_once=lambda tag: generate('MC'))
                with contextlib.redirect_stdout(io.StringIO()), \
                        patch.dict(sys.modules, {'analysis_functions': analysis_io}):
                    exec(''.join(cells[9]['source']), scope)
                summary = scope['batch_summary']
                self.assertEqual(len(loaded), 2 if per_size else 1)
                self.assertEqual(summary.L0.tolist(), [16, 32] if per_size else [32, 32])
                for row in summary.itertuples():
                    self.assertEqual(row.model_tag, Path(row.checkpoint_filename).stem)
                    frame, path = load_observable_csv(
                        row.dataset_dir, 'CatFlow', row.L, 21, row.model_tag, None,
                        row.L0, .05, .01)
                    self.assertEqual(str(path), row.catflow_path)
                    self.assertTrue((frame.training_ensemble_size == 6450).all())
                    summaries = list((Path(row.dataset_dir) / 'analysis' / 'batches').glob('*.csv'))
                    # The current exporter groups by data directory, evaluation size and version.
                    expected = summary[summary.dataset_dir.eq(row.dataset_dir)]
                    self.assertEqual(len(summaries), len(expected))
                    match = [p for p in summaries if p.name.endswith(f'_L{row.L}_v{row.version_idx}.csv')]
                    self.assertEqual(len(match), 1)
                    self.assertIn(row.model_tag, match[0].name)
                    self.assertEqual(pd.read_csv(match[0]).L.tolist(),[row.L])

    def test_ensemble_and_revision_have_separate_cohorts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cohorts = set()
            for ensemble, revision in ((3200, None), (6450, None), (6450, 1), (6450, 2)):
                filename = checkpoint_filename(32, ensemble, .1, revision)
                (root / filename).touch()
                checkpoint = resolve_checkpoint(root, 32, ensemble, .1, revision)
                cohort = dataset_directory(root, checkpoint.stem, 32, training_delta_t=.1)
                cohorts.add(cohort)
                tag = format_run_tag(checkpoint.stem, .1, .01, 21, 32)
                (cohort / 'observables').mkdir(parents=True)
                path = cohort / 'observables' / f'Ising_Data_MC_L16_{tag}.csv'
                pd.DataFrame(dict(Temperature=[1.5, 3.], D2=[2., 3.],
                                  model_tag=checkpoint.stem, run_tag=tag, L0=32,
                                  training_delta_T=.1, inference_delta_T=.01)).to_csv(path, index=False)
                _, selected = load_observable_csv(
                    cohort, 'MC', 16, 21, checkpoint.stem, None, 32, .1, .01)
                self.assertEqual(selected, path)
                moments = load_moments(cohort, [16], [21], checkpoint.stem, None, 32,
                                       training_delta_t=.1, inference_delta_t=.01)
                self.assertEqual(moments.covariance.tolist(), [2., 3.])
            self.assertEqual(len(cohorts), 4)

    def test_revision_is_required_when_only_versioned_weights_exist(self):
        with tempfile.TemporaryDirectory() as directory:
            for revision in (1, 2):
                (Path(directory) / checkpoint_filename(32, 6450, .1, revision)).touch()
            with self.assertRaisesRegex(FileNotFoundError, 'training_checkpoint_revision'):
                resolve_checkpoint(directory, 32, 6450, .1)

    def test_identity_must_match_training_settings(self):
        for L, delta in ((64, .05), (32, .1)):
            with self.subTest(L=L, delta=delta), self.assertRaises(ValueError):
                dataset_directory('/unused', 'Ising_L32_ens6450_dT0.05', L,
                                  training_delta_t=delta)

    def test_legacy_reads_are_explicit_and_do_not_leak_into_new_cohort(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            legacy = dataset_directory(root, 'T0.05_2', 32, training_delta_t=.05)
            (legacy / 'observables').mkdir(parents=True)
            tag = format_run_tag('T0.05_2', .05, .01, 21, 32)
            path = legacy / 'observables' / f'Ising_Data_MC_L16_{tag}.csv'
            pd.DataFrame(dict(Temperature=[1.5, 3.], model_tag='T0.05_2',
                              run_tag=tag)).to_csv(path, index=False)
            for model, run in (('T0.05', 2), ('T0.05_2', None)):
                _, selected = load_observable_csv(legacy, 'MC', 16, 21, model, run, 32, .05, .01)
                self.assertEqual(selected, path)
            tag = 'Ising_L32_ens6450_dT0.05'
            cohort = dataset_directory(root, tag, 32, training_delta_t=.05)
            self.assertNotEqual(cohort, legacy)
            self.assertEqual(load_observable_csv(cohort, 'MC', 16, 21, tag, None, 32, .05, .01),
                             (None, None))


if __name__ == '__main__':
    unittest.main()
