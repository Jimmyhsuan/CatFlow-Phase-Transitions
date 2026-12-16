import tempfile
import unittest

import numpy as np
import torch

from Potts_model.analysis_functions import (
    save_potts_distribution, distributions_complete, plot_potts_distributions,
)


class TestPottsDistributions(unittest.TestCase):
    def test_ordered_sectors_histograms_and_connected_background(self):
        spins = torch.stack([torch.full((4, 4), a) for a in range(3)])
        with tempfile.TemporaryDirectory() as directory:
            path = save_potts_distribution(spins, 1., directory, 'CatFlow', 'different_1', 3,
                                           batch_size=2)
            with np.load(path) as d:
                np.testing.assert_allclose(d['energy_per_spin'], -2)
                np.testing.assert_allclose(d['magnetization_per_spin'], 1)
                np.testing.assert_allclose(d['G_axis'], 1)
                np.testing.assert_allclose(d['C_axis'], 1)
                self.assertAlmostEqual(float(d['chi_connected']), 16.)
                self.assertAlmostEqual(float(d['chi_from_C']), 16.)
                for key in ['m', 'e']:
                    self.assertAlmostEqual(float((d[f'P_{key}'] * np.diff(d[f'{key}_bin_edges'])).sum()), 1.)
                    self.assertEqual(int(d[f'{key}_counts'].sum()), 3)
            self.assertTrue(distributions_complete(directory, 'CatFlow', 4, 'different_1', 3, [1.]))
            self.assertFalse(distributions_complete(directory, 'MC', 4, 'different_1', 3, [1.]))

    def test_random_correlations_match_direct_pairs_and_sampler_observables(self):
        from Potts_model.lattice_field_mcmc.matter_fields.nearest_neighbor_coupling.samplers import PottsModel2D
        torch.manual_seed(17)
        spins = torch.randint(3, (11, 5, 5))
        sampler = PottsModel2D.__new__(PottsModel2D)
        torch.nn.Module.__init__(sampler)
        sampler.device = torch.device('cpu')
        sampler.spins, sampler.L, sampler.q, sampler.J = spins[None], 5, 3, 1.
        with tempfile.TemporaryDirectory() as directory:
            path = save_potts_distribution(spins, 1.1, directory, 'MC', 1, 3, batch_size=3)
            with np.load(path) as d:
                self.assertAlmostEqual(d['energy_per_spin'].mean(), sampler.compute_average_energy().item(), places=6)
                self.assertAlmostEqual(d['magnetization_per_spin'].mean(), sampler.compute_magnetization().item(), places=6)
                occ = torch.nn.functional.one_hot(spins, 3).double().mean((0, 1, 2)).numpy()
                for r in range(3):
                    raw = .5 * ((spins == spins.roll(r, -1)).double().mean().item()
                                + (spins == spins.roll(r, -2)).double().mean().item())
                    self.assertAlmostEqual(d['G_axis'][r], (3*raw-1)/2, places=6)
                    self.assertAlmostEqual(d['C_axis'][r], 1.5*(raw-(occ**2).sum()), places=6)

    def test_plot_saved_pair_and_validation(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        with tempfile.TemporaryDirectory() as directory:
            spins = torch.zeros((3, 4, 4), dtype=torch.long)
            for source, T in [('MC', 1.0000001), ('CatFlow', 1.)]:
                save_potts_distribution(spins, T, directory, source, 1, 2)
            fig = plot_potts_distributions(directory, 4, 1, 2, 1., mc_temperature=1.0000001)
            self.assertEqual(len(fig.axes), 3)
            plt.close(fig)
            with self.assertRaises(ValueError):
                save_potts_distribution(spins+2, 1., directory, 'MC', 1, 2)


if __name__ == '__main__':
    unittest.main()
