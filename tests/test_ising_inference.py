import unittest
from unittest.mock import patch

import torch
from torch import nn

from Ising_model.inference_funciton import ODEFunc, generate_with_torchdiffeq


class TemperatureModel(nn.Module):
    """Strongly favor opposite spin channels on either side of T=2."""

    def forward(self, state, time, conditions):
        score = (conditions[0] - 2).view(-1, 1, 1).expand_as(state[:, 0])
        return torch.stack((-10 * score, 10 * score), dim=1)


class TestIsingInference(unittest.TestCase):
    def make_generator(self, **overrides):
        arguments = dict(
            model=TemperatureModel(),
            temperature_list=[1.0, 3.0, 1.0],
            ensemble_size=3,
            num_steps=8,
            temp_chunk_size=2,
            sample_batch_size=4,
            lattice_w=3,
            lattice_h=2,
            device="cpu",
        )
        arguments.update(overrides)
        return generate_with_torchdiffeq(**arguments)

    def test_chunk_labels_tail_batches_and_spin_mapping(self):
        # The first batch crosses a temperature boundary; both chunks have tails.
        for solver in ("euler", "midpoint", "heun2", "heun3", "rk4"):
            with self.subTest(solver=solver), patch(
                "Ising_model.inference_funciton.tqdm", side_effect=lambda x, **kw: x
            ):
                generator = self.make_generator(solver=solver)
                torch.manual_seed(42)
                chunks = list(generator.generate_chunks())
                self.assertEqual(len(chunks), 2)
                for (spins, labels), temperatures in zip(
                    chunks, ([1.0, 3.0], [1.0])
                ):
                    self.assertEqual(spins.shape, (len(temperatures), 3, 2, 3))
                    self.assertEqual(spins.dtype, torch.int8)
                    self.assertEqual(spins.device.type, "cpu")
                    self.assertEqual(labels.dtype, torch.float32)
                    self.assertEqual(labels.device.type, "cpu")
                    expected_labels = torch.tensor(temperatures)[:, None].expand(-1, 3)
                    torch.testing.assert_close(labels, expected_labels)
                    expected_spins = torch.where(labels < 2, -1, 1)
                    torch.testing.assert_close(
                        spins, expected_spins[:, :, None, None].expand_as(spins).to(
                            torch.int8
                        )
                    )
                self.assertIsNone(generator.ode_func.cond)
                self.assertFalse(generator.model.training)

    def test_velocity_formula_and_replacing_conditions(self):
        state = torch.randn(2, 2, 2, 3)
        time = torch.tensor(0.4)
        model = TemperatureModel()
        ode = ODEFunc(model, torch.tensor([1.0, 3.0]))
        for condition in (torch.tensor([1.0, 3.0]), torch.tensor([3.0, 1.0])):
            ode.set_condition(condition)
            expected = (
                model(state, time.expand(2), [condition]).softmax(dim=1) - state
            ) / (1 - time + 5e-3)
            torch.testing.assert_close(ode(time, state), expected)
        ode.set_condition(None)
        with self.assertRaisesRegex(RuntimeError, "Condition must be set"):
            ode(time, state)
        ode.set_condition(torch.tensor([1.0]))
        with self.assertRaisesRegex(ValueError, "batch size"):
            ode(time, state)

    def test_condition_is_cleared_on_solver_failure(self):
        generator = self.make_generator()
        with patch(
            "Ising_model.inference_funciton.odeint",
            side_effect=RuntimeError("solver failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "solver failed"):
                next(generator.generate_chunks())
        self.assertIsNone(generator.ode_func.cond)

    def test_compiled_model_is_used_and_compiled_only_once(self):
        # Stop at endpoint allocation so CUDA hardware is not needed.
        original = TemperatureModel()
        compiled = TemperatureModel()
        generator = self.make_generator(
            model=original, device="cuda", compile_model=True
        )
        with patch.object(original, "to", return_value=original), patch.object(
            compiled, "to", return_value=compiled
        ), patch(
            "Ising_model.inference_funciton.torch.compile", return_value=compiled
        ) as compile_call, patch(
            "Ising_model.inference_funciton.torch.tensor",
            side_effect=RuntimeError("stop before CUDA allocation"),
        ):
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "stop before CUDA"):
                    next(generator.generate_chunks())
                self.assertIs(generator.ode_func.model, compiled)
            compile_call.assert_called_once_with(original, mode="reduce-overhead")

    def test_invalid_arguments(self):
        for override in (
            {"temperature_list": []},
            {"temperature_list": [float("nan")]},
            {"temperature_list": [float("inf")]},
            {"temperature_list": [1e100]},
            {"temperature_list": [-1.0]},
            {"eps": 0},
            {"eps": -1},
            {"eps": float("nan")},
            {"eps": float("inf")},
            {"ensemble_size": 0},
            {"num_steps": 0},
            {"temp_chunk_size": 0},
            {"sample_batch_size": 0},
            {"lattice_h": 0},
            {"lattice_w": 0},
            {"solver": "unsupported"},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.make_generator(**override)


if __name__ == "__main__":
    unittest.main()
