"""Physical identities and failure cases for the recovered plotting dependency."""

import itertools
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from Ising_model.analysis_functions import (
    sample_moments, derivative_curves, fit_derivative_peaks, load_moments,
    load_observable_csv, format_run_tag,
)


class TestIsingLogDerivative(unittest.TestCase):
    def test_overwritten_main_csv_supersedes_old_covariance_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'observables').mkdir()
            (root/'analysis'/'covariance').mkdir(parents=True)
            tag = format_run_tag('T0.05_1', .1, .01, 1, 32)
            stem = f'Ising_Data_MC_L16_{tag}'
            main = root/'observables'/f'{stem}.csv'
            archived = root/'analysis'/'covariance'/f'{stem}_20261025T000000Z_old.csv'
            pd.DataFrame({'Temperature': [2.1, 2.8], 'D2': [1., 2.]}).to_csv(archived, index=False)
            pd.DataFrame({'Temperature': [1.5, 3.0], 'D2': [3., 4.]}).to_csv(main, index=False)
            os.utime(archived, (100, 100))
            os.utime(main, (200, 200))
            frame, path = load_observable_csv(root, 'MC', 16, 1, 'T0.05', 1, 32, .1, .01)
            self.assertEqual(path, main)
            self.assertEqual(frame.Temperature.tolist(), [1.5, 3.0])
            # A subsequent regeneration with overwrite disabled must still win.
            os.utime(archived, (300, 300))
            _, path = load_observable_csv(root, 'MC', 16, 1, 'T0.05', 1, 32, .1, .01)
            self.assertEqual(path, archived)

    def test_d2_csv_to_peak_scaling_and_regenerated_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'observables').mkdir()
            (root/'analysis'/'covariance').mkdir(parents=True)
            for L in (16, 20, 24):
                for version in (1, 2):
                    tag = format_run_tag('T0.05_1', .1, .01, version, 32)
                    stem = f'Ising_Data_MC_L{L}_{tag}'
                    T = np.linspace(2.1, 2.8, 71)
                    frame = pd.DataFrame(dict(Temperature=T, D2=L**1.25*(1-(T-2.4)**2),
                        m2_mean=np.exp(.4/T), D2_status='ok', L=L, L0=32, source='MC',
                        model_tag='T0.05_1', run_tag=tag, training_delta_T=.1,
                        inference_delta_T=.01, Susceptibility=7.))
                    frame.assign(D2=0.).to_csv(root/'observables'/f'{stem}.csv', index=False)
                    frame.assign(D2=1.).to_csv(root/'analysis'/'covariance'/f'{stem}_20261024T000000Z_old.csv', index=False)
                    newest = root/'analysis'/'covariance'/f'{stem}_20261024T010000Z_new.csv'
                    frame.to_csv(newest, index=False)
                    selected, path = load_observable_csv(root, 'MC', L, version, 'T0.05', 1, 32, .1, .01)
                    self.assertEqual(path, newest)
                    self.assertTrue((selected.Susceptibility == 7.).all())
            moments = load_moments(root, [16, 20, 24], [1, 2], 'T0.05', 1, 32,
                                   training_delta_t=.1, inference_delta_t=.01)
            self.assertEqual(len(moments), 3*2*71)
            self.assertEqual(set(moments.k), {2})
            self.assertEqual(set(moments.input_format), {'D2_csv'})
            curves, inventory = derivative_curves(moments)
            self.assertTrue((inventory.n_versions == 2).all())
            self.assertTrue((inventory.n_T_common == 71).all())
            peaks, summary = fit_derivative_peaks(curves)
            fit = summary.query("source == 'MC' and method == 'covariance' and k == 2").iloc[0]
            self.assertEqual(fit.status, 'ok')
            self.assertAlmostEqual(fit.nu, .8)
            self.assertTrue(summary.query('k == 1').nu.isna().all())

    def test_d2_only_csv_and_invalid_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'observables').mkdir()
            tag = format_run_tag('T0.05_1', .1, .01, 1, 32)
            path = root/'observables'/f'Ising_Data_Cat_Model_L16_{tag}.csv'
            frame = pd.DataFrame({'Temperature': np.linspace(2.1, 2.8, 71), 'D2': 2.})
            frame.to_csv(path, index=False)
            moments = load_moments(root, [16], [1], 'T0.05', 1, 32,
                                   training_delta_t=.1, inference_delta_t=.01)
            curves, _ = derivative_curves(moments)
            self.assertTrue(curves.query("method == 'temperature_derivative'").D.isna().all())
            self.assertTrue((curves.query("method == 'covariance'").D == 2.).all())
            frame.assign(L0=64).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'L0'):
                load_moments(root, [16], [1], 'T0.05', 1, 32,
                             training_delta_t=.1, inference_delta_t=.01)

    def test_covariance_matches_exact_enumeration(self):
        spins = np.array(list(itertools.product((-1., 1.), repeat=4))).reshape(-1, 2, 2)
        energy = -(spins * (np.roll(spins, -1, axis=1) + np.roll(spins, -1, axis=2))).sum((1, 2))
        magnetization = spins.mean((1, 2))
        # beta=0 gives a uniform ensemble, so all 16 states have equal weights.
        for k in (1, 2):
            def exact_log_moment(beta):
                weights = np.exp(-beta * energy)
                return np.log(np.dot(weights, np.abs(magnetization)**k)/weights.sum())
            delta = 1e-6
            numerical = (exact_log_moment(delta)-exact_log_moment(-delta))/(2*delta)
            _, covariance = sample_moments(energy, magnetization, k)
            self.assertAlmostEqual(covariance, numerical, places=7)

    def test_temperature_derivative_has_correct_sign_and_units(self):
        temperatures = np.linspace(1.5, 3, 101)
        rows = [dict(source='MC', L=8, k=1, version=v, T=T,
                     moment=np.exp(0.4/T), covariance=0.4)
                for v in (1, 2) for T in temperatures]
        curves, inventory = derivative_curves(pd.DataFrame(rows))
        numerical = curves.loc[curves.method == 'temperature_derivative', 'D']
        np.testing.assert_allclose(numerical, 0.4, rtol=3e-4)
        self.assertEqual(inventory.iloc[0].n_T_common, 101)

    def test_peak_scaling_and_boundary_rejection(self):
        rows = [dict(source='MC', method='covariance', k=2, L=L, T=T,
                     D=L**1.25*(1-(T-2.2)**2))
                for L in (8, 16, 32) for T in np.linspace(1.8, 2.6, 9)]
        peaks, summary = fit_derivative_peaks(pd.DataFrame(rows))
        row = summary.loc[(summary.source == 'MC') & (summary.method == 'covariance')
                          & (summary.k == 2)].iloc[0]
        self.assertAlmostEqual(row.nu, 0.8)
        self.assertEqual(row.status, 'ok')
        frame = pd.DataFrame(rows)
        frame['D'] = frame['T'] * frame['L']
        peaks, summary = fit_derivative_peaks(frame)
        self.assertTrue(peaks.D_peak.isna().all())
        self.assertFalse((summary.status == 'ok').any())

    def test_missing_and_sparse_data_do_not_create_exponents(self):
        with tempfile.TemporaryDirectory() as directory:
            moments = load_moments(directory, [16], [1], 'T0.05', 1, 32)
            curves, inventory = derivative_curves(moments)
            peaks, summary = fit_derivative_peaks(curves)
            self.assertTrue(peaks.empty)
            self.assertTrue(summary.nu.isna().all())
        rows = [dict(source='MC', method='covariance', k=1, L=16, T=T, D=D)
                for T, D in [(1.5, 1), (2.2, 4), (3, 1)]]
        peaks, _ = fit_derivative_peaks(pd.DataFrame(rows))
        self.assertEqual(peaks.iloc[0].status, 'insufficient_temperature_points')

    def test_archive_precedence_and_run_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for folder, energies in [('distributions', [-8., 0]), ('jsd_samples', [-80., 0])]:
                (root/folder).mkdir()
                np.savez(root/folder/'Ising_MC_L2_T0.05_1_different_1_TrainL32_T2.npz',
                         temperature=2., L=2, J=1., energy_total=energies,
                         magnetization_total=[4., 0])
            moments = load_moments(root, [2], [1], 'T0.05', 1, 32)
            self.assertEqual(len(moments), 2)
            np.testing.assert_allclose(moments.covariance, 4.)
            self.assertTrue(load_moments(root, [2], [2], 'T0.05', 1, 32).empty)


if __name__ == '__main__':
    unittest.main()
