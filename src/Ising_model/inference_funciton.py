import math

import torch
import torch.nn as nn
from torchdiffeq import odeint
from tqdm import tqdm
import numpy as np


def temperature_grid(start=1.5, stop=3.0, step=0.01):
    """Return the grid from start to stop with step and the exact Ising Tc for J=kB=1."""
    tc = 2 / np.log(1 + np.sqrt(2))
    if not (0 < start < tc < stop and step > 0):
        raise ValueError("Require 0 < start < Tc < stop and step > 0")
    intervals = int(round((stop - start) / step))
    if intervals < 1 or not np.isclose(intervals * step, stop - start):
        raise ValueError("Temperature span must be an integer multiple of step")
    return np.unique(np.append(np.linspace(start, stop, intervals + 1), tc))


class ODEFunc(nn.Module):
    """Map a two-channel Ising state and flow time to a temperature-conditioned velocity."""

    def __init__(self, model, cond=None, eps=5e-3):
        """Store model, condition cond and denominator offset eps for velocity evaluation."""
        super().__init__()
        self.model = model
        self.eps = float(eps)
        if not math.isfinite(self.eps) or self.eps <= 0:
            raise ValueError("eps must be finite and positive.")
        self.register_buffer("cond", None, persistent=False)
        self.set_condition(cond)

    def set_condition(self, cond):
        """Replace the batch condition with cond or clear it when cond is None."""
        self.cond = None if cond is None else cond.detach().reshape(-1)

    def forward(self, t, state):
        """Return the conditional velocity of state at flow time t."""
        if self.cond is None:
            raise RuntimeError("Condition must be set before solving the ODE.")

        batch_size = state.shape[0]
        if self.cond.shape[0] != batch_size:
            raise ValueError(
                "Condition batch size does not match state batch size: "
                f"condition={self.cond.shape[0]}, state={batch_size}."
            )

        time_input = t.expand(batch_size)
        state = state.float()
        logits = self.model(state, time_input, [self.cond])
        endpoint_probabilities = torch.softmax(logits.float(), dim=1)
        return (endpoint_probabilities - state) / (1.0 - t + self.eps)


class generate_with_torchdiffeq:
    """Generate batches of Ising spins and temperature labels from a trained model and
    temperature grid.

    temp_chunk_size controls temperatures per CPU output chunk;
    sample_batch_size bounds configurations per device batch.
    num_steps is the number of fixed integration intervals on [0, 1].
    Set compile_model=True to compile only the model on CUDA, once per
    generator. Compilation has an initial cost; eager execution is the default.
    """

    def __init__(
        self,
        model,
        temperature_list,
        ensemble_size,
        num_steps,
        temp_chunk_size,
        sample_batch_size,
        lattice_w,
        lattice_h,
        device,
        eps=5e-3,
        solver="heun3",
        compile_model=False,
    ):
        """Configure the model, temperature grid, lattice, integration settings and sampling
        batches.
        """
        self.model = model
        self.temperature_list = [float(temp) for temp in temperature_list]
        self.ensemble_size = int(ensemble_size)
        self.num_steps = int(num_steps)
        self.temp_chunk_size = int(temp_chunk_size)
        self.sample_batch_size = int(sample_batch_size)
        self.lattice_h = int(lattice_h)
        self.lattice_w = int(lattice_w)
        self.device = torch.device(device)
        self.eps = float(eps)
        self.solver = solver
        self.compile_model = bool(compile_model)
        self._model_compiled = False

        self._validate_arguments()
        self.ode_func = ODEFunc(model=self.model, eps=self.eps)

    def _validate_arguments(self):
        """Raise an error for invalid temperatures, batch sizes, lattice dimensions or solver
        settings.
        """
        if not self.temperature_list:
            raise ValueError("temperature_list must not be empty.")
        # Conditions are sent to the model as float32.
        temperatures = torch.tensor(
            self.temperature_list, dtype=torch.float32, device="cpu"
        )
        if not torch.isfinite(temperatures).all():
            raise ValueError("Temperatures must be finite in float32.")
        if (temperatures < 0).any():
            raise ValueError("Temperatures must be non-negative.")
        if not math.isfinite(self.eps) or self.eps <= 0:
            raise ValueError("eps must be finite and positive.")

        for name in (
            "ensemble_size", "num_steps", "temp_chunk_size", "sample_batch_size"
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive.")
        if self.lattice_h <= 0 or self.lattice_w <= 0:
            raise ValueError("Lattice dimensions must be positive.")

        valid_solvers = {"euler", "midpoint", "heun2", "heun3", "rk4"}
        if self.solver not in valid_solvers:
            raise ValueError(
                f"Unsupported solver: {self.solver}. "
                f"Supported solvers are {sorted(valid_solvers)}."
            )

    def generate_chunks(self):
        """Yield CPU pairs of spins and temperatures in temperature-major order.

        spins: int8 [temperatures_in_chunk, ensemble_size, H, W], values ±1.
        temperatures: float32 [temperatures_in_chunk, ensemble_size].
        """
        self.model.to(self.device)
        self.model.eval()
        if (
            self.compile_model
            and self.device.type == "cuda"
            and not self._model_compiled
        ):
            self.model = torch.compile(self.model, mode="reduce-overhead")
            self._model_compiled = True
        # Always use the current model, including the compiled wrapper.
        self.ode_func.model = self.model

        num_temps = len(self.temperature_list)
        chunk_starts = range(0, num_temps, self.temp_chunk_size)
        print("Starting chunked CatFlow generation with torchdiffeq.")
        print(f"Total temperature chunks: {len(chunk_starts)}")
        print(f"Temperatures per chunk: {self.temp_chunk_size}")
        print(f"Device sample batch size: {self.sample_batch_size}")
        print(f"ODE solver: {self.solver}")
        print(f"ODE integration steps: {self.num_steps}")

        # Request only endpoints, retaining the fixed internal integration grid.
        t_eval = torch.tensor([0.0, 1.0], dtype=torch.float32, device=self.device)
        step_size = 1.0 / self.num_steps

        for temp_start in tqdm(chunk_starts, desc="Processing temperature chunks"):
            temp_chunk = self.temperature_list[
                temp_start:temp_start + self.temp_chunk_size
            ]
            chunk_num_temps = len(temp_chunk)
            chunk_total_samples = chunk_num_temps * self.ensemble_size
            target_temps_cpu = torch.tensor(
                temp_chunk, dtype=torch.float32, device="cpu"
            )
            labels_chunk = target_temps_cpu[:, None].expand(
                chunk_num_temps, self.ensemble_size
            ).clone()
            flat_conditions_cpu = labels_chunk.reshape(-1)
            flat_spins_cpu = torch.empty(
                (chunk_total_samples, self.lattice_h, self.lattice_w),
                dtype=torch.int8,
                device="cpu",
            )

            for sample_start in range(0, chunk_total_samples, self.sample_batch_size):
                sample_end = min(
                    sample_start + self.sample_batch_size, chunk_total_samples
                )
                condition_batch = flat_conditions_cpu[sample_start:sample_end].to(
                    self.device
                )
                with torch.inference_mode():
                    initial_state = torch.randn(
                        (sample_end - sample_start, 2, self.lattice_h, self.lattice_w),
                        dtype=torch.float32,
                        device=self.device,
                    )
                    self.ode_func.set_condition(condition_batch)
                    try:
                        solution = odeint(
                            self.ode_func,
                            initial_state,
                            t_eval,
                            method=self.solver,
                            options={"step_size": step_size},
                        )
                        # Channel 0 maps to -1; channel 1 maps to +1.
                        final_spins = (2 * solution[-1].argmax(dim=1) - 1).to(
                            torch.int8
                        )
                        flat_spins_cpu[sample_start:sample_end].copy_(final_spins.cpu())
                    finally:
                        self.ode_func.set_condition(None)

                # Release device tensors before the next batch or CPU chunk yield.
                del condition_batch, initial_state, solution, final_spins

            data_chunk = flat_spins_cpu.view(
                chunk_num_temps, self.ensemble_size, self.lattice_h, self.lattice_w
            )
            yield data_chunk, labels_chunk
            del data_chunk, labels_chunk, flat_spins_cpu
            del flat_conditions_cpu, target_temps_cpu

        print("\n--- Chunked CatFlow generation finished ---")
