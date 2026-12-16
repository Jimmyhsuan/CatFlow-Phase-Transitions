import unittest

import torch

from Potts_model.lattice_field_mcmc import PottsModel2D


def make_potts_sampler(
    spins: torch.Tensor,
    q: int = 3,
    temperature: float = 2.0,
) -> PottsModel2D:
    """Build a lightweight sampler instance without running MCMC warm-up."""
    sampler = PottsModel2D.__new__(PottsModel2D)
    torch.nn.Module.__init__(sampler)
    sampler.device = torch.device("cpu")
    sampler.L = spins.shape[-1]
    sampler.J = 1.0
    sampler.q = q
    sampler.T = torch.tensor([temperature], dtype=torch.float32)
    sampler.spins = spins.to(torch.long)
    return sampler


class TestPottsObservables(unittest.TestCase):
    def test_uniform_configuration_has_energy_minus_two_per_site(self):
        spins = torch.zeros((1, 4, 4, 4), dtype=torch.long)
        sampler = make_potts_sampler(spins)

        energy = sampler.compute_average_energy()

        torch.testing.assert_close(energy, torch.tensor([-2.0]))

    def test_uniform_configuration_has_unit_magnetization(self):
        spins = torch.zeros((1, 4, 4, 4), dtype=torch.long)
        sampler = make_potts_sampler(spins)

        magnetization = sampler.compute_magnetization()

        torch.testing.assert_close(magnetization, torch.tensor([1.0]))

    def test_balanced_configuration_has_zero_magnetization(self):
        balanced = torch.tensor([[0, 1, 2], [1, 2, 0], [2, 0, 1]])
        spins = balanced[None, None].repeat(1, 4, 1, 1)
        sampler = make_potts_sampler(spins)

        magnetization = sampler.compute_magnetization()

        torch.testing.assert_close(magnetization, torch.tensor([0.0]))

    def test_susceptibility_includes_volume_and_temperature(self):
        ordered = torch.zeros((3, 3), dtype=torch.long)
        balanced = torch.tensor([[0, 1, 2], [1, 2, 0], [2, 0, 1]])
        spins = torch.stack([ordered, balanced])[None]
        sampler = make_potts_sampler(spins, temperature=3.0)

        susceptibility = sampler.compute_susceptibility()

        # m = [1, 0]. Existing Potts susceptibility uses population variance 0.25.
        # Therefore L^2 * var(m) / T = 9*0.25/3.
        torch.testing.assert_close(susceptibility, torch.tensor([0.75]))


if __name__ == "__main__":
    unittest.main()
