import unittest

import torch

from Ising_model.lattice_field_mcmc import IsingModel2D


def make_ising_sampler(spins: torch.Tensor, temperature: float = 2.0) -> IsingModel2D:
    """Build a lightweight sampler instance without running MCMC warm-up."""
    sampler = IsingModel2D.__new__(IsingModel2D)
    torch.nn.Module.__init__(sampler)
    sampler.device = torch.device("cpu")
    sampler.L = spins.shape[-1]
    sampler.J = 1.0
    sampler.T = torch.tensor([temperature], dtype=torch.float32)
    sampler.spins = spins.to(torch.float32)
    return sampler


class TestIsingObservables(unittest.TestCase):
    def test_uniform_configuration_has_energy_minus_two_per_site(self):
        spins = torch.ones((1, 4, 4, 4))
        sampler = make_ising_sampler(spins)

        energy = sampler.compute_average_energy()

        torch.testing.assert_close(energy, torch.tensor([-2.0], dtype=torch.float64))

    def test_uniform_configuration_has_zero_domain_wall_density(self):
        spins = torch.ones((1, 4, 4, 4))
        sampler = make_ising_sampler(spins)

        density = sampler.compute_domain_wall_density()

        torch.testing.assert_close(density, torch.tensor([0.0]))

    def test_checkerboard_configuration_has_unit_domain_wall_density(self):
        checkerboard = torch.tensor(
            [
                [1, -1, 1, -1],
                [-1, 1, -1, 1],
                [1, -1, 1, -1],
                [-1, 1, -1, 1],
            ],
            dtype=torch.float32,
        )
        spins = checkerboard[None, None].repeat(1, 4, 1, 1)
        sampler = make_ising_sampler(spins)

        density = sampler.compute_domain_wall_density()

        torch.testing.assert_close(density, torch.tensor([1.0]))

    def test_susceptibility_includes_volume_and_temperature(self):
        ordered = torch.ones((2, 2))
        zero_magnetization = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
        spins = torch.stack([ordered, zero_magnetization])[None]
        sampler = make_ising_sampler(spins, temperature=2.0)

        susceptibility = sampler.compute_susceptibility()

        # m = [1, 0], so L^2 * (<m^2> - <|m|>^2) / T = 4*(0.5-0.25)/2.
        torch.testing.assert_close(susceptibility, torch.tensor([0.5]))


if __name__ == "__main__":
    unittest.main()
