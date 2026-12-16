"""Check peak resolution and free-intercept FSS against known synthetic data."""
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from Potts_model.analysis_functions import (
    exact_tc, fit_fss, get_peak_quadratic, load_peak_data, scaling_variable,
)


class TestPottsFSS(unittest.TestCase):
    def test_nonuniform_peak_with_duplicate_and_invalid_rows(self):
        T = np.array([0.8, 0.93, 1.07, 1.2])
        chi = 5 - 10 * (T - 1.02) ** 2
        peak, status = get_peak_quadratic(
            np.r_[T[::-1], T[1], np.nan, np.inf],
            np.r_[chi[::-1], chi[1], 1, 1],
        )
        self.assertAlmostEqual(peak, 1.02)
        self.assertEqual(status, "quadratic")

    def test_unresolved_peaks(self):
        self.assertEqual(get_peak_quadratic([1, 2, 3], [3, 2, 1]), (1.0, "boundary"))
        self.assertEqual(get_peak_quadratic([1, 2, 3], [1, 1, 1])[1], "flat_curve")
        self.assertEqual(get_peak_quadratic([1, 2], [2, 1])[1], "insufficient_points")

    def test_scaling_and_temperature_conventions(self):
        L = np.array([16, 32, 64], dtype=float)
        for q, p in [(2, 1), (3, 1.2), (4, 1.5), (5, 2), (8, 2)]:
            with self.subTest(q=q):
                np.testing.assert_allclose(scaling_variable(L, q, False)[0], L ** -p)
        np.testing.assert_allclose(scaling_variable(L, 4)[0], L ** -1.5 * np.log(L) ** 0.75)
        self.assertAlmostEqual(exact_tc(2), 1.1345926571065)
        self.assertAlmostEqual(exact_tc(3, J=2), 2 * exact_tc(3))
        for q in [1, 2.5, True]:
            with self.assertRaises(ValueError):
                exact_tc(q)

    def test_fss_recovers_free_intercept_for_all_q(self):
        L = np.array([16, 20, 24, 32, 64], dtype=float)
        for q in [2, 3, 4, 5, 6, 10]:
            for correction in [False, True]:
                with self.subTest(q=q, correction=correction):
                    x, _ = scaling_variable(L, q, correction)
                    # Deliberately different from exact_tc: fitting must not use the reference.
                    expected = 0.87654321
                    stats = pd.DataFrame(dict(L=L, Tc_mean=expected + 2.5*x, Tc_sem=0.001))
                    result = fit_fss(stats, q, min_L=20, q4_log_correction=correction)
                    self.assertAlmostEqual(result["Tc"], expected)
                    self.assertAlmostEqual(result["slope"], 2.5)
                    self.assertEqual(result["n_L"], 4)
        with self.assertRaises(ValueError):
            fit_fss(stats, 3, min_L=32)

    def test_missing_sources_version_sem_and_boundary_filter(self):
        with tempfile.TemporaryDirectory() as folder:
            T = np.array([0.8, 0.9, 1.0, 1.1, 1.2])
            for version, center in [(1, 0.97), (2, 1.03)]:
                pd.DataFrame(dict(Temperature=T, Susceptibility=5-(T-center)**2)).to_csv(
                    Path(folder) / f"Potts_Data_Cat_Model_L16_different_{version}_q3.csv", index=False)
            pd.DataFrame(dict(Temperature=T, Susceptibility=T)).to_csv(
                Path(folder) / "Potts_Data_Cat_Model_L16_different_3_q3.csv", index=False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                stats, diag = load_peak_data(folder, 3, [16], [1, 2, 3, 4])
                mc_stats, _ = load_peak_data(folder, 3, [16], [1], source="MC")
                singleton, _ = load_peak_data(folder, 3, [16], [1])
            self.assertTrue(mc_stats.empty)
            self.assertEqual(stats.n_versions.iloc[0], 2)
            self.assertAlmostEqual(stats.Tc_mean.iloc[0], 1.0)
            self.assertAlmostEqual(stats.Tc_sem.iloc[0], 0.03)
            self.assertTrue(np.isnan(singleton.Tc_sem.iloc[0]))
            self.assertEqual(diag.loc[~diag.used, "status"].tolist(), ["boundary", "missing_file"])


if __name__ == "__main__":
    unittest.main()
