"""Finite-size Tc comparisons use paired MC peaks and preserve missing data."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from Ising_model.analysis_functions import (
    dataset_directory, finite_size_tc_errors, format_run_tag,
)
from Ising_model.checkpoint_naming import checkpoint_filename


class TestFiniteSizeTc(unittest.TestCase):
    def write_curve(self, root, ensemble, delta, version, source, center,
                    *, temperatures=None, legacy_tag=None):
        tag = legacy_tag or Path(checkpoint_filename(32, ensemble, delta)).stem
        directory = dataset_directory(root, tag, 32, training_delta_t=delta) / 'observables'
        directory.mkdir(parents=True, exist_ok=True)
        run = format_run_tag(tag, delta, .01, version, 32)
        prefix = 'MC' if source == 'MC' else 'Cat_Model'
        path = directory / f'Ising_Data_{prefix}_L32_{run}.csv'
        T = np.linspace(1.5, 3., 151) if temperatures is None else temperatures
        pd.DataFrame(dict(Temperature=T, Susceptibility=10 - (T-center)**2,
                          source=source, L=32, L0=32, training_ensemble_size=ensemble,
                          model_tag=tag, run_tag=run,
                          training_delta_T=delta, inference_delta_T=.01)).to_csv(path, index=False)
        return path

    def test_relative_error_is_averaged_after_pairing_repeat_peaks(self):
        with tempfile.TemporaryDirectory() as directory:
            for version, mc, cat in ((1, 2.3, 2.4), (2, 2.2, 2.4)):
                for source, center in (('MC', mc), ('CatFlow', cat)):
                    self.write_curve(directory, 3200, .05, version, source, center)
            cohorts = [dict(training_ensemble_size=3200, training_delta_T=.05),
                       dict(training_ensemble_size=6450, training_delta_T=.05)]
            summary, audit = finite_size_tc_errors(directory, cohorts, (1, 2, 3))
            expected = np.array([.1/2.3, .2/2.2])
            self.assertEqual(summary.n_pairs.tolist(), [2, 0])
            self.assertAlmostEqual(summary.iloc[0].relative_error_mean, expected.mean())
            self.assertAlmostEqual(summary.iloc[0].relative_error_sem,
                                   expected.std(ddof=1)/np.sqrt(2))
            self.assertTrue(np.isnan(summary.iloc[1].relative_error_mean))
            self.assertEqual(len(audit.query("status == 'missing_pair'")), 4)
            self.assertTrue(audit.query("status == 'ok'").MC_path.str.endswith('.csv').all())

    def test_boundary_peaks_and_mismatched_grids_are_not_zero_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            for source in ('MC', 'CatFlow'):
                self.write_curve(directory, 3200, .1, 1, source, 4.)
            self.write_curve(directory, 3200, .1, 2, 'MC', 2.3)
            self.write_curve(directory, 3200, .1, 2, 'CatFlow', 2.3,
                             temperatures=np.linspace(1.5, 3., 31))
            summary, audit = finite_size_tc_errors(
                directory, [dict(training_ensemble_size=3200, training_delta_T=.1)], (1, 2))
            self.assertEqual(audit.status.tolist(), ['unresolved_peak', 'temperature_grid_mismatch'])
            self.assertTrue(audit.relative_error.isna().all())
            self.assertEqual(summary.iloc[0].n_pairs, 0)

    def test_single_legacy_pair_requires_explicit_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            for source in ('MC', 'CatFlow'):
                self.write_curve(directory, 6450, .05, 21, source, 2.35,
                                 legacy_tag='T0.05_2')
            cohort = dict(training_ensemble_size=6450, training_delta_T=.05)
            new, _ = finite_size_tc_errors(directory, [cohort], (21,))
            self.assertEqual(new.iloc[0].n_pairs, 0)
            old, _ = finite_size_tc_errors(directory, [dict(
                cohort, model_tag='T0.05_2', ensemble_count_basis='historical_inferred')], (21,))
            self.assertEqual(old.iloc[0].n_pairs, 1)
            self.assertAlmostEqual(old.iloc[0].relative_error_mean, 0.)
            self.assertTrue(np.isnan(old.iloc[0].relative_error_sem))
            self.assertEqual(old.iloc[0].ensemble_count_basis, 'historical_inferred')

    def test_conflicting_models_for_same_curve_point_are_rejected(self):
        cohort = dict(training_ensemble_size=6450, training_delta_T=.1, revision=1)
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, 'only one'):
            finite_size_tc_errors(directory, [cohort, dict(cohort, revision=2)], (1,))


if __name__ == '__main__':
    unittest.main()
