"""Scientific invariants for temperature-wide Ising JSD analysis."""

import unittest
import tempfile
import sys
from pathlib import Path

import numpy as np
import torch
import csv

from Ising_model.analysis_functions import (
    analyze, jsd_samples, probability_masses, collect_ising_jsd_samples, inference_jsd_curve,
)
from Ising_model.lattice_field_mcmc.matter_fields.nearest_neighbor_coupling.spin_distribution_stats import (
    compute_ising_sample_observables,
)


class TestIsingJSD(unittest.TestCase):
    def test_inference_curve_preserves_signed_m_and_each_temperature(self):
        positive = collect_ising_jsd_samples(torch.ones(3, 4, 4))
        negative = collect_ising_jsd_samples(-torch.ones(5, 4, 4))
        # Equal E distributions, disjoint signed M distributions.
        curve = inference_jsd_curve({2.1: positive, 2.2: positive},
                                    {2.1: negative, 2.2: positive})
        np.testing.assert_allclose(curve.JSD_E, 0.)
        np.testing.assert_allclose(curve.JSD_M, [np.log(2), 0.])
        self.assertEqual(list(curve.Temperature), [2.1, 2.2])
        self.assertEqual(list(curve.n_cat), [3, 3])
        self.assertEqual(list(curve.n_mc), [5, 3])
        self.assertTrue(curve.log_base.eq('e').all())

    def test_inference_curve_rejects_missing_or_invalid_pairs(self):
        values = dict(energy_total=np.array([-8., 0.]), magnetization_total=np.array([4., 0.]))
        for cat, mc in [({}, {}), ({2.1: values}, {2.2: values})]:
            with self.assertRaises(ValueError):
                inference_jsd_curve(cat, mc)
        bad = dict(energy_total=np.array([-8.]), magnetization_total=np.array([4., 0.]))
        with self.assertRaises(ValueError):
            inference_jsd_curve({2.1: bad}, {2.1: values})
        bad = dict(energy_total=np.array([np.nan, 0.]), magnetization_total=np.array([4., 0.]))
        with self.assertRaises(ValueError):
            inference_jsd_curve({2.1: bad}, {2.1: values})

    def test_three_diagnostic_targets_reject_nearby_grid_points(self):
        from Ising_model.analysis_functions import diagnostic_phase, diagnostic_temperature_points

        targets = diagnostic_temperature_points(1.5, 3.0)
        grid = np.unique(np.append(np.linspace(1.5, 3.0, 151), targets['Tc'])).astype(np.float32)
        selected = [diagnostic_phase(T, targets) for T in grid]
        self.assertEqual([x for x in selected if x is not None], ['TL', 'Tc', 'TH'])
        nearby = np.nextafter(np.float32(targets['Tc']), np.float32(np.inf))
        self.assertIsNone(diagnostic_phase(nearby, targets))
        with self.assertRaises(ValueError):
            diagnostic_temperature_points(2.5, 3.0)

    def test_filename_tags_separate_training_and_inference_spacing(self):
        from Ising_model.analysis_functions import format_training_tag, format_run_tag

        self.assertEqual(format_training_tag('T0.05_1', .1, 32),
                         'T0.05_1_dTtrain0.1_TrainL32')
        tag = format_run_tag('T0.05_1', .1, .01, 2, 32)
        self.assertEqual(tag, 'T0.05_1_dTtrain0.1_dTeval0.01_different_2_TrainL32')
        self.assertNotEqual(tag, format_run_tag('T0.05_1', .1, .05, 2, 32))
        with self.assertRaises(ValueError):
            format_run_tag('T0.05_1', .1, .01, '../bad', 32)

    def test_dataset_directory_uses_actual_training_grid(self):
        from Ising_model.analysis_functions import dataset_directory

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'catalog').mkdir()
            with (root / 'catalog/experiments.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['model_tag', 'L0', 'training_delta_T', 'dataset_dir'])
                writer.writeheader()
                writer.writerow(dict(model_tag='T0.05_1', L0=32, training_delta_T=0.1,
                                     dataset_dir='delta_T_0.1/L0_32/model_T0.05_1'))
            expected = root / 'delta_T_0.1/L0_32/model_T0.05_1'
            self.assertEqual(dataset_directory(root, 'T0.05_1', 32), expected)
            with self.assertRaisesRegex(ValueError, 'disagrees'):
                dataset_directory(root, 'T0.05_1', 32, training_delta_t=0.05)
            with self.assertRaises(ValueError):
                dataset_directory(root, 'T0.05_2', 32)
            self.assertEqual(dataset_directory(root, 'T0.05_2', 16, training_delta_t=0.2),
                             root / 'delta_T_0.2/L0_16/model_T0.05_2')

    def test_discover_organized_archive_kinds_and_collisions(self):
        from Ising_model.analysis_functions import discover

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            name = 'Ising_MC_L8_T0.05_1_different_1_TrainL32_T2.npz'
            for kind in ('distributions', 'jsd_samples'):
                path = root / 'delta_T_0.1/L0_32/model_T0.05_1' / kind
                path.mkdir(parents=True)
                (path / name).touch()
            selected = discover(root, archive_kind='jsd_samples')
            self.assertEqual(len(selected), 1)
            self.assertEqual(next(iter(selected.values())).parent.name, 'jsd_samples')
            other = root / 'another/jsd_samples'
            other.mkdir(parents=True)
            (other / name).touch()
            with self.assertRaisesRegex(ValueError, 'Ambiguous'):
                discover(root, archive_kind='jsd_samples')

    def test_full_temperature_grid_contains_only_three_diagnostics(self):
        from Ising_model.inference_funciton import temperature_grid

        values = temperature_grid()
        tc = 2 / np.log(1 + np.sqrt(2))
        self.assertEqual(len(values), 152)
        self.assertIn(tc, values)
        self.assertEqual(np.isclose(values[:, None], [1.5, tc, 3.0],
                                    rtol=0, atol=1e-8).any(axis=1).sum(), 3)

    def test_analysis_keeps_every_temperature_and_requires_validated_baseline(self):
        # Small artificial fixtures exercise I/O only; never research results.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for temperature in [1.5, 2.0, 2.2691853, 2.5, 3.0]:
                for source, run, seed in [("MC", "a", 1), ("Cat", "a", 2), ("MC", "b", 3)]:
                    np.savez(root / f"Ising_{source}_L2_{run}_T{temperature}.npz",
                             energy_total=[-8, 0, 0, 8], magnetization_total=[-4, 0, 0, 4],
                             temperature=temperature, L=2, J=1, seed=seed)
            rows = analyze(root, root / "analysis", runs=["a"], bin_counts=(), sample_counts=())
            self.assertEqual(len(rows), 10)
            self.assertTrue(all(row["jsd_cat_mc"] == 0 for row in rows))
            self.assertTrue(all(row["jsd_mc_mc"] is None for row in rows))
            self.assertTrue((root / "analysis/energy_jsd.pdf").exists())
            with self.assertRaises(FileExistsError):
                analyze(root, root / "analysis", runs=["a"], bin_counts=(), sample_counts=())

    def test_jsd_identities_and_zeros(self):
        a = np.array([-2, -2, 0, 2])
        b = np.array([0, 2, 2, 2])
        self.assertAlmostEqual(jsd_samples(a, a), 0)
        self.assertAlmostEqual(jsd_samples(a, b), jsd_samples(b, a))
        self.assertAlmostEqual(jsd_samples([0, 0], [1, 1]), np.log(2))
        for method in ("discrete", "histogram"):
            p, q = probability_masses(a, b, method=method, bins=4)
            self.assertAlmostEqual(p.sum(), 1)
            self.assertAlmostEqual(q.sum(), 1)
            value = jsd_samples(a, b, method=method, bins=4)
            self.assertTrue(np.isfinite(value))
            self.assertGreaterEqual(value, 0)
            self.assertLessEqual(value, np.log(2) + 1e-12)

    def test_scipy_returns_distance(self):
        from scipy.spatial.distance import jensenshannon

        a = np.array([-2, -2, 0, 2])
        b = np.array([0, 2, 2, 2])
        p, q = probability_masses(a, b)
        self.assertAlmostEqual(jsd_samples(a, b), jensenshannon(p, q, base=np.e)**2)

    def test_small_ising_observables(self):
        all_up = torch.ones((2, 2))
        checker = torch.tensor([[1., -1.], [-1., 1.]])
        values = compute_ising_sample_observables(torch.stack([all_up, checker]))
        np.testing.assert_array_equal(values["energy_total"].numpy(), [-8, 8])
        np.testing.assert_array_equal(values["magnetization_total"].numpy(), [4, 0])

    def test_saved_sample_archive_preserves_signed_magnetization(self):
        # The notebook imports this module from its Ising_model working directory.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/Ising_model"))
        from analysis_functions import save_jsd_samples

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.npz"
            spins = torch.stack([torch.ones(2, 2), -torch.ones(2, 2)])
            save_jsd_samples(spins, 1.5, path, seed=7,
                             metadata=dict(L0=32, training_delta_T=.1,
                                           inference_delta_T=.01, phase='TL'))
            with np.load(path) as archive:
                np.testing.assert_array_equal(archive["energy_total"], [-8, -8])
                np.testing.assert_array_equal(archive["magnetization_total"], [4, -4])
                self.assertEqual(int(archive["seed"]), 7)
                self.assertEqual(int(archive['L0']), 32)
            from Ising_model.analysis_functions import read_archive
            restored = read_archive(path)
            self.assertEqual(restored['L0'], 32)
            self.assertEqual(restored['training_delta_T'], .1)
            self.assertEqual(restored['phase'], 'TL')
            with self.assertRaises(FileExistsError):
                save_jsd_samples(spins, 1.5, path, seed=8)

    def test_sample_size_sensitivity_is_reportable(self):
        a = np.array([-2]*50 + [2]*50)
        b = np.array([-2]*60 + [2]*40)
        full = jsd_samples(a, b)
        small = jsd_samples(a[:20], b[:20])
        self.assertTrue(np.isfinite(full))
        self.assertTrue(np.isfinite(small))


if __name__ == "__main__":
    unittest.main()
