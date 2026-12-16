import math
import torch
import matplotlib.pyplot as plt
from torch.distributions import Normal
from typing import Tuple
import numpy as np
import torch.nn as nn
from torchvision.transforms import v2
from tqdm import tqdm
from torch.utils.data import Dataset

class RandomCircularShift(nn.Module):
    """Randomly applies a periodic spatial translation to a 2D configuration.

    Args:
        p (float): Probability of applying the shift.

    Input:
        img (torch.Tensor): Tensor with spatial dimensions in the last two
            axes, e.g. ``[C, H, W]`` or ``[B, C, H, W]``.

    Returns:
        torch.Tensor: The input tensor after a random circular shift along the
        two spatial dimensions. The tensor shape is unchanged.
    """
    def __init__(self, p=0.75):
        """Set the probability p of applying a circular shift."""
        super().__init__()
        self.p = p

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """Return img with a random periodic shift or leave it unchanged."""
        if torch.rand(1).item() >= self.p:
            return img
        h, w = img.shape[-2:]
        shift_y = torch.randint(0, h, (1,)).item()
        shift_x = torch.randint(0, w, (1,)).item()
        return torch.roll(img, shifts=(shift_y, shift_x), dims=(-2, -1))
    

class RandomSpinFlip(nn.Module):
    """Map an Ising configuration to its spin inverse or the original configuration."""

    def __init__(self, p=0.5):
        """Set the probability p of inverting the spins."""
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return x with its two spin channels exchanged or unchanged."""
        if x.ndim < 3:
            raise ValueError(f"Expected at least 3 dimensions (..., C, H, W), got {tuple(x.shape)}.")

        channel_dim = -3
        if x.shape[channel_dim] != 2:
            raise ValueError(f"Expected Ising one-hot channel dimension of size 2, got {x.shape[channel_dim]}.")

        return x.flip(dims=[channel_dim]) if torch.rand((), device=x.device) < self.p else x


class VectorizedAugmentor:
    """Augment configurations in chunks on the selected device and return spins and matching
    labels.
    """
    def __init__(self, 
                 transforms_pipeline: v2.Compose, 
                 augmentation_factor: int,
                 chunk_size: int,
                 device: torch.device):
        """Initializes the augmentation pipeline.

        Args:
            transforms_pipeline (v2.Compose): Torchvision transform sequence
                applied to replicated configurations.
            augmentation_factor (int): Total multiplicative factor of the
                output data set. For example, 4 gives one original copy plus
                three augmented copies.
            chunk_size (int): Number of samples processed per device chunk.
            device (torch.device): Device used for transformation operations.
        """
        if augmentation_factor < 1:
            raise ValueError("augmentation_factor must be at least 1.")
            
        self.transforms = transforms_pipeline
        self.factor = augmentation_factor
        self.chunk_size = chunk_size
        self.device = device

    def _augment_chunk_gpu(self, spin_chunk_chw: torch.Tensor) -> torch.Tensor:
        """Applies the transform pipeline to replicated configurations.

        Args:
            spin_chunk_chw (torch.Tensor): Batch of spin configurations with
                shape ``[B, C, H, W]``.

        Returns:
            torch.Tensor: Augmented configurations with shape
            ``[(augmentation_factor - 1) * B, C, H, W]``. If no augmented copy
            is requested, an empty tensor with compatible trailing dimensions is
            returned.
        """
        repeat_times = self.factor - 1
        if repeat_times <= 0:
            return torch.empty(0, *spin_chunk_chw.shape[1:], device=self.device)

        repeated_spins = spin_chunk_chw.repeat_interleave(repeat_times, dim=0)
        
        augmented_spins = self.transforms(repeated_spins)
        
        return augmented_spins

    def process(self, spins_numpy: np.ndarray, labels_numpy: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Augments a NumPy data set and returns CPU tensors.

        Args:
            spins_numpy (np.ndarray): Input spin configurations with shape
                ``[N, H, W, C]``.
            labels_numpy (np.ndarray): Scalar condition or label for each
                configuration, with shape ``[N]``.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Augmented spin configurations
            with shape ``[augmentation_factor * N, H, W, C]`` and matching
            labels with shape ``[augmentation_factor * N]``. Both tensors are
            returned on CPU.
        """
        print(f"Augmenting configurations (total multiplier: {self.factor}x)...")
        
        all_data_chunks_cpu = []
        all_labels_chunks_cpu = []

        spins_tensor_cpu = torch.from_numpy(spins_numpy).permute(0, 3, 1, 2).float()
        labels_tensor_cpu = torch.from_numpy(labels_numpy).float()
        
        num_samples = spins_tensor_cpu.shape[0]

        for i in tqdm(range(0, num_samples, self.chunk_size), desc="Processing batches of configurations"):
            spin_chunk = spins_tensor_cpu[i:i + self.chunk_size].to(self.device)
            label_chunk = labels_tensor_cpu[i:i + self.chunk_size].to(self.device)
            
            augmented_data_chunk = self._augment_chunk_gpu(spin_chunk)

            combined_spin_chunk = torch.cat(
                [spin_chunk, augmented_data_chunk], dim=0
            )

            # Group augmented labels by source sample to match repeat_interleave.
            combined_label_chunk = torch.cat(
                [
                    label_chunk,
                    label_chunk.repeat_interleave(self.factor - 1)
                ],
                dim=0,
            )

            # Move completed chunks to the CPU to limit peak device memory.
            all_data_chunks_cpu.append(combined_spin_chunk.cpu())
            all_labels_chunks_cpu.append(combined_label_chunk.cpu())
            
            del spin_chunk, label_chunk, augmented_data_chunk, combined_spin_chunk, combined_label_chunk
            torch.cuda.empty_cache()

        print("Combining batches...")
        final_spins_tensor = torch.cat(all_data_chunks_cpu, dim=0)
        final_temps_tensor = torch.cat(all_labels_chunks_cpu, dim=0)

        final_spins_tensor = final_spins_tensor.permute(0, 2, 3, 1)

        print(f"Final spin tensor shape: {final_spins_tensor.shape}")
        print(f"Final label tensor shape: {final_temps_tensor.shape}")
        
        return final_spins_tensor, final_temps_tensor



def logit_normal_sampler(shape: tuple, sigma_logit: float = 1.0, device = 'cpu') -> torch.Tensor:
    """Generates samples from a Logit-Normal distribution centered at 0.5.

    This function uses the Logit-Normal distribution to generate samples within
    the (0, 1) interval that are concentrated around 0.5. This is achieved by:
    1. Sampling from a Normal distribution with mean 0 and standard deviation
       `sigma_logit`: `X ~ Normal(0, sigma_logit)`.
    2. Applying the sigmoid function: `Z = sigmoid(X) = 1 / (1 + exp(-X))`.

    Since sigmoid(0) = 0.5, centering the underlying Normal distribution at 0
    results in Logit-Normal samples concentrated around 0.5. The parameter
    sigma_logit controls the degree of concentration: smaller values lead to
    samples being more tightly clustered around 0.5.

    This approach provides a way to generate samples concentrated at 0.5 within
    (0, 1) based on the Normal/Log-Normal family of distributions.

    Args:
        shape (tuple): The desired shape of the output tensor.
        sigma_logit (float, optional): The standard deviation for the underlying
            Normal(0, sigma_logit) distribution. Must be > 0. Controls the
            concentration around 0.5 (smaller sigma -> more concentrated).
            Defaults to 1.0.
        device (str, optional): The device on which to return the sampling.

    Returns:
        torch.Tensor: A tensor of the specified shape containing samples from the
                      Logit-Normal distribution centered at 0.5.

    Raises:
        ValueError: If sigma_logit is not positive.
    """
    if not sigma_logit > 0:
        raise ValueError(f"Parameter sigma_logit must be positive, but got {sigma_logit}")

    base_normal_dist = Normal(0.0, sigma_logit)

    normal_samples = base_normal_dist.sample(shape)

    logit_normal_samples = torch.sigmoid(normal_samples)

    return logit_normal_samples.to(device)

if __name__ == "__main__":
    num_samples = 1000000
    # Smaller logit standard deviations concentrate samples near 0.5.
    param_sigma_logit = 1.0

    centered_samples = logit_normal_sampler(
        (num_samples,),
        sigma_logit=param_sigma_logit
    )

    plt.figure(figsize=(10, 6))
    plt.hist(centered_samples.cpu().numpy(), bins=1000, density=True, alpha=0.75,
             color='mediumseagreen', label=f'LogitNormal(mu=0, sigma={param_sigma_logit:.2f}) Samples')
    plt.xlabel('Value')
    plt.ylabel('Density')

    title = (f'Logit-Normal Distribution Centered at 0.5\n'
             f'(Normal mean=0.0, sigma={param_sigma_logit:.2f})')
    plt.title(title)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.legend()
    plt.ylim(bottom=0)
    plt.axvline(0.5, color='red', linestyle='--', linewidth=1.5, label='Center (0.5)')
    plt.legend()
    plt.tight_layout()
    plt.show()

def find_closest_factor(a, b):
    """
    Given two numbers, A and B, find the factor of A that is closest to B.

    Args:
        a (int): The number from which to find the factors.
        b (int): The number to which the factor should be closest.

    Returns:
        int: The factor of A that is closest to B.
             Returns None if A is less than or equal to 0.
    """
    if a <= 0:
        return None

    factors = set()
    for i in range(1, int(math.sqrt(a)) + 1):
        if a % i == 0:
            factors.add(i)
            factors.add(a // i)

    closest_factor = min(factors, key=lambda x: abs(x - b))

    return closest_factor


def spins_to_simplex(spins_array):
    """Converts Ising spin values to a two-channel one-hot representation.

    Args:
        spins_array (np.ndarray): Array of Ising spins with values ``-1`` or
            ``1`` and arbitrary leading shape.

    Returns:
        np.ndarray: One-hot tensor with shape ``spins_array.shape + (2,)``.
        Channel 0 represents spin ``-1`` and channel 1 represents spin ``1``.
    """
    simplex_representation  = np.zeros(spins_array.shape + (2,), dtype=np.float32)
    simplex_representation[spins_array == 1, 1] = 1.0
    simplex_representation[spins_array == -1, 0] = 1.0

    return simplex_representation


class IsingDirichletDataset(Dataset):
    """Dataset wrapper for preprocessed Ising configurations and conditions.

    Args:
        spins_tensor (torch.Tensor): Spin/simplex tensor indexed along the
            first dimension.
        temps_tensor (torch.Tensor): Temperature or conditioning tensor with
            the same leading dimension.
    """

    def __init__(self, spins_tensor, temps_tensor):
        """Store spins_tensor and temps_tensor as paired training data."""
        self.spins = spins_tensor
        self.temps = temps_tensor

    def __len__(self):
        """Return the number of stored spin configurations."""
        return self.spins.shape[0]

    def __getitem__(self, idx):
        """Return the spin configuration and temperature at idx."""
        return self.spins[idx], self.temps[idx]
    

def sample_from_conditional_path(target_simplex: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Samples an interpolated state on the CatFlow conditional path.

    Args:
        target_simplex (torch.Tensor): Target one-hot/simplex state with shape
            ``[B, H, W, K]``.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: ``xt`` with the same shape as
        ``target_simplex`` and sampled times ``t`` with shape ``[B]``.
    """
    B, H, W, K = target_simplex.shape

    x1 = target_simplex
    
    t = logit_normal_sampler(shape=(B,), device=target_simplex.device)
    t_reshaped = t[:, None, None, None]

    x0 = torch.randn_like(target_simplex, device=target_simplex.device)

    xt = x1*t_reshaped + x0*(1.-t_reshaped)


    return xt, t

def timestep_scheduler(t: torch.Tensor, mu: float = 0.0, sigma: float = 1.0, upper_bound: float = 1.0) -> torch.Tensor:
    """
    Remaps a 1D time tensor 't' using the formula: t' = upper_bound * exp(mu) / (exp(mu) + (upper_bound/t - 1)**sigma).

    This function applies a non-linear transformation to the input tensor,
    often used for creating non-linear schedules (e.g., in diffusion models).
    The transformation is controlled by the parameters 'mu' and 'sigma', which
    adjust the curvature of the mapping. The output tensor 't_prime' will
    typically be in the range [0, 1], depending on the input tensor 't'.

    Args:
        t (torch.Tensor): A 1-dimensional input tensor, typically containing
                          values within the range [0, 1].
        mu (float, optional): A parameter that controls the mean of the
                            transformation. Defaults to 0.0.
        sigma (float, optional): A parameter that controls the standard deviation
                            of the transformation. Defaults to 1.0.
        upper_bound (float, optional): The upper bound for the transformation,
                            typically set to 1.0. This parameter scales the
                            output tensor to ensure it remains within a desired range.

    Returns:
        torch.Tensor: The transformed 1-dimensional tensor t'.

    Raises:
        ValueError: If the input tensor 't' is not 1-dimensional.
        ValueError: If the denominator in the transformation becomes zero,
                    which would lead to division by zero.
    """
    if t.dim() != 1:
        raise ValueError("Input tensor 't' must be 1-dimensional.")

    denominator = (torch.exp(mu * torch.ones_like(t)) + (upper_bound/t - 1)**sigma)

    if torch.any(denominator == 0):
        raise ValueError("Division by zero encountered in time_scheduler.")

    t_prime = upper_bound * torch.exp(mu * torch.ones_like(t)) / denominator

    return t_prime
