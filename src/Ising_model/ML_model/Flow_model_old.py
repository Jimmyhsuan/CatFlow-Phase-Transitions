import math
from typing import Optional, Sequence, Tuple
import unittest
import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
from torch import Tensor
import logging

torch.set_float32_matmul_precision('high')
sympy_interp_logger = logging.getLogger("torch.utils._sympy.interp")
sympy_interp_logger.setLevel(logging.ERROR)


def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    """Apply embedding-dependent affine modulation to an NCHW feature map.

    In this model, modulation is applied after ``RMSNorm2d``. It therefore
    implements adaptive RMS normalization rather than conventional LayerNorm.

    Args:
        x: Feature map with shape ``(B, C, H, W)``.
        shift: Per-sample channel shift with shape ``(B, C)``.
        scale: Per-sample channel scale with shape ``(B, C)``.

    Returns:
        Modulated feature map with the same shape as ``x``.
    """
    return x * (1 + scale.unsqueeze(-1).unsqueeze(-1)) + shift.unsqueeze(-1).unsqueeze(-1)


class RMSNorm2d(nn.Module):
    """Return the feature map after channel-wise RMS normalization at each site.

    For every batch element and spatial site, this layer normalizes over the
    channel axis only:

        x / sqrt(mean_c(x^2) + eps)

    Unlike LayerNorm, RMSNorm does not subtract the channel mean.

    Attributes:
        eps: Numerical-stability constant.
        elementwise_affine: Whether to apply a learnable channel-wise scale.
        scale: Learnable scale with shape ``(C,)`` when affine mode is enabled.
    """
    def __init__(self, num_features: int, eps: float = 1e-6, elementwise_affine: bool = True):
        """Initialize channel-wise RMS normalization.

        Args:
            num_features: Number of channels ``C``.
            eps: Value added inside the square root for numerical stability.
            elementwise_affine: If ``True``, learn one multiplicative scale per
                channel. No additive bias is used.
        """
        super().__init__()
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if self.elementwise_affine:
            self.scale = nn.Parameter(torch.ones(num_features))
        else:
            self.register_parameter('scale', None)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass for RMSNorm2d.

        Args:
            x: The input tensor of shape (B, C, H, W).

        Returns:
            The normalized tensor.
        """
        norm_factor = torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + self.eps)
        x_norm = x * norm_factor
        if self.elementwise_affine:
            scale_reshaped = self.scale.view(1, -1, 1, 1)
            return x_norm * scale_reshaped
        return x_norm


class SinusoidalPosEmb(nn.Module):
    """Map a batch of scalar inputs to sinusoidal embedding vectors.

    Despite the historical class name, this module is used for scalar
    conditioning variables, not for spatial lattice coordinates.

    Attributes:
        embedding_dim: Output feature dimension. Odd values are rounded up.
        max_period: Controls the lowest angular frequency.
        factor: Multiplicative scaling applied to the scalar input.
    """
    def __init__(self, embedding_dim: int, max_period: int = 100, factor: float = 1.0):
        """Initializes the SinusoidalPosEmb module.

        Args:
            embedding_dim: The desired dimension of the embedding.
            max_period: The maximum period for the sinusoidal functions.
            factor: A multiplicative factor applied to the input tensor.
        """
        super().__init__()
        if not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be a positive integer, got {embedding_dim}")
        self.max_period = max_period
        self.embedding_dim = embedding_dim if embedding_dim % 2 == 0 else embedding_dim + 1
        half_dim = self.embedding_dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half_dim, dtype=torch.float32) / half_dim)
        self.register_buffer('freqs', freqs)
        self.factor = factor

    def forward(self, x: Tensor) -> Tensor:
        """Generates sinusoidal embeddings for the input tensor.

        Args:
            x: A 1D tensor of values to be embedded.

        Returns:
            A 2D tensor of shape (len(x), embedding_dim) containing the embeddings.
        """
        args = x.float().unsqueeze(1) * self.freqs.unsqueeze(0) * self.factor
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class MLPEmbedder(nn.Module):
    """Refine a sinusoidal embedding with a two-layer MLP and return a vector of the same
    width.
    """
    def __init__(self, in_dim: int):
        """Build a two-layer network with input and output width in_dim."""
        super().__init__()
        self.mlp_emb_in_layer = nn.Linear(in_dim, 4 * in_dim, bias=True)
        self.mlp_emb_act = nn.SiLU()
        self.mlp_emb_out_layer = nn.Linear(4 * in_dim, in_dim, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        """Return the learned embedding of x with its original feature width."""
        h = self.mlp_emb_in_layer(x)
        h = self.mlp_emb_act(h)
        h = self.mlp_emb_out_layer(h)
        return h

# Pair-wise rotation used by RoPE
def rotate_pairs(x: Tensor) -> Tensor:
    """Rotate every adjacent pair in the last dimension.

    For each pair:

        (x_0, x_1) -> (-x_1, x_0)

    Args:
        x:
            Tensor whose final dimension is even.

    Returns:
        Tensor with the same shape as x.
    """
    if x.shape[-1] % 2 != 0:
        raise ValueError(
            "The final dimension must be even for pair-wise rotation, "
            f"but received {x.shape[-1]}."
        )

    x_pairs = x.reshape(
        *x.shape[:-1],
        -1,
        2,
    )

    rotated_pairs = torch.stack(
        [
            -x_pairs[..., 1],
            x_pairs[..., 0],
        ],
        dim=-1,
    )

    return rotated_pairs.flatten(
        start_dim=-2,
    )

# Toroidal 2D RoPE
class ToroidalRoPE2D(nn.Module):
    """Rotate spatial queries and keys along the two periodic lattice axes.

    The head dimension is divided equally into:

        - y-axis rotary features;
        - x-axis rotary features.

    Integer Fourier harmonics of the normalized torus coordinates are used
    so that the embedding is exactly periodic, for the current ``H`` and ``W``,
    under:

        y -> y + H
        x -> x + W

    Expected input shape:

        q, k: (B, num_heads, H * W, head_dim)

    Constraint:

        head_dim % 4 == 0

    because each axis receives head_dim / 2 features, and every rotary
    feature requires a pair of channels.
    """

    def __init__(
        self,
        head_dim: int,
    ) -> None:
        """Register the periodic harmonics for an attention head of width head_dim."""
        super().__init__()

        if head_dim <= 0:
            raise ValueError(
                f"head_dim must be positive, got {head_dim}."
            )

        if head_dim % 4 != 0:
            raise ValueError(
                "ToroidalRoPE2D requires head_dim to be divisible by 4. "
                f"Received head_dim={head_dim}."
            )

        self.head_dim = head_dim

        # Split the head evenly between the two lattice axes.
        self.axis_dim = head_dim // 2

        # Each harmonic occupies a sine/cosine pair.
        self.num_pairs_per_axis = self.axis_dim // 2

        # Integer harmonics ensure exact periodicity.
        harmonics = torch.arange(
            start=1,
            end=self.num_pairs_per_axis + 1,
            dtype=torch.float32,
        )

        self.register_buffer(
            "harmonics",
            harmonics,
            persistent=False,
        )

    def _axis_rotation(
        self,
        positions: Tensor,
        period: int,
        output_dtype: torch.dtype,
    ) -> Tuple[Tensor, Tensor]:
        """Return cosine and sine tensors in output_dtype for positions wrapped with period."""
        if period <= 0:
            raise ValueError(
                f"period must be positive, got {period}."
            )

        base_angle = (
            2.0
            * math.pi
            * positions.to(dtype=torch.float32)
            / float(period)
        )

        angles = (
            base_angle[:, None]
            * self.harmonics[None, :]
        )

        # Both channels of a feature pair rotate by the same angle.
        cos = angles.cos().repeat_interleave(
            repeats=2,
            dim=-1,
        )

        sin = angles.sin().repeat_interleave(
            repeats=2,
            dim=-1,
        )

        return (
            cos.to(dtype=output_dtype),
            sin.to(dtype=output_dtype),
        )

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        height: int,
        width: int,
    ) -> Tuple[Tensor, Tensor]:
        """Return q and k rotated on the periodic lattice of the given height and width."""
        if q.shape != k.shape:
            raise ValueError(
                "q and k must have identical shapes, but received "
                f"{tuple(q.shape)} and {tuple(k.shape)}."
            )

        if q.ndim != 4:
            raise ValueError(
                "q and k must have shape "
                "(B, num_heads, H * W, head_dim), "
                f"but received {tuple(q.shape)}."
            )

        if q.shape[-1] != self.head_dim:
            raise ValueError(
                f"Expected head_dim={self.head_dim}, "
                f"but received {q.shape[-1]}."
            )

        expected_tokens = height * width

        if q.shape[-2] != expected_tokens:
            raise ValueError(
                f"Expected {expected_tokens} spatial tokens for "
                f"height={height}, width={width}, "
                f"but received {q.shape[-2]}."
            )

        # Row-major token index: y * width + x.
        grid_y, grid_x = torch.meshgrid(
            torch.arange(
                height,
                device=q.device,
            ),
            torch.arange(
                width,
                device=q.device,
            ),
            indexing="ij",
        )

        positions_y = grid_y.reshape(-1)
        positions_x = grid_x.reshape(-1)

        cos_y, sin_y = self._axis_rotation(
            positions=positions_y,
            period=height,
            output_dtype=q.dtype,
        )

        cos_x, sin_x = self._axis_rotation(
            positions=positions_x,
            period=width,
            output_dtype=q.dtype,
        )

        # Broadcast the rotation over batches and heads.
        cos_y = cos_y[None, None, :, :]
        sin_y = sin_y[None, None, :, :]

        cos_x = cos_x[None, None, :, :]
        sin_x = sin_x[None, None, :, :]

        q_y, q_x = q.split(
            self.axis_dim,
            dim=-1,
        )

        k_y, k_x = k.split(
            self.axis_dim,
            dim=-1,
        )

        q_y = (
            q_y * cos_y
            + rotate_pairs(q_y) * sin_y
        )

        k_y = (
            k_y * cos_y
            + rotate_pairs(k_y) * sin_y
        )

        q_x = (
            q_x * cos_x
            + rotate_pairs(q_x) * sin_x
        )

        k_x = (
            k_x * cos_x
            + rotate_pairs(k_x) * sin_x
        )

        q_rotated = torch.cat(
            [q_y, q_x],
            dim=-1,
        )

        k_rotated = torch.cat(
            [k_y, k_x],
            dim=-1,
        )

        return q_rotated, k_rotated

# Learned periodic relative-position bias
class PeriodicRelativePositionBias2D(nn.Module):
    """Map relative lattice displacements to an additive attention bias for each head.

    The construction is translation invariant on the torus. Because signed
    x/y features are retained separately, it does not by itself enforce
    reflection or 90-degree rotation symmetry.

    The bias uses seven geometric features:

        1. sin(2 pi dy / H)
        2. cos(2 pi dy / H)
        3. sin(2 pi dx / W)
        4. cos(2 pi dx / W)
        5. normalized shortest periodic y-distance
        6. normalized shortest periodic x-distance
        7. normalized radial periodic distance

    The output has shape:

        (1, num_heads, H * W, H * W)

    and can be passed directly as an additive attention mask to
    torch.nn.functional.scaled_dot_product_attention.
    """

    def __init__(
        self,
        num_heads: int,
        hidden_dim: int = 64,
    ) -> None:
        """Set up the displacement network with hidden width hidden_dim and num_heads outputs."""
        super().__init__()

        if num_heads <= 0:
            raise ValueError(
                f"num_heads must be positive, got {num_heads}."
            )

        if hidden_dim <= 0:
            raise ValueError(
                f"hidden_dim must be positive, got {hidden_dim}."
            )

        self.num_heads = num_heads
        self.num_relative_features = 7

        self.relative_bias_network = nn.Sequential(
            nn.Linear(
                self.num_relative_features,
                hidden_dim,
                bias=True,
            ),
            nn.SiLU(),
            nn.Linear(
                hidden_dim,
                num_heads,
                bias=True,
            ),
        )

        # Start from zero bias. At initialization, attention is controlled
        # by content similarity and RoPE only.
        nn.init.zeros_(
            self.relative_bias_network[-1].weight
        )

        nn.init.zeros_(
            self.relative_bias_network[-1].bias
        )

    @staticmethod
    def _relative_features(
        height: int,
        width: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Return pairwise periodic features for the given grid, device and dtype."""
        if height <= 0 or width <= 0:
            raise ValueError(
                "height and width must be positive, but received "
                f"height={height}, width={width}."
            )

        grid_y, grid_x = torch.meshgrid(
            torch.arange(
                height,
                device=device,
            ),
            torch.arange(
                width,
                device=device,
            ),
            indexing="ij",
        )

        positions_y = grid_y.reshape(-1)
        positions_x = grid_x.reshape(-1)

        # Signed displacement: position_i - position_j.
        displacement_y = (
            positions_y[:, None]
            - positions_y[None, :]
        )

        displacement_x = (
            positions_x[:, None]
            - positions_x[None, :]
        )

        angle_y = (
            2.0
            * math.pi
            * displacement_y.to(torch.float32)
            / float(height)
        )

        angle_x = (
            2.0
            * math.pi
            * displacement_x.to(torch.float32)
            / float(width)
        )

        # Unsigned shortest periodic distance:
        #     Delta_y = min(|dy|, H - |dy|)
        #     Delta_x = min(|dx|, W - |dx|)
        absolute_y = displacement_y.abs()
        absolute_x = displacement_x.abs()

        shortest_y = torch.minimum(
            absolute_y,
            height - absolute_y,
        ).to(torch.float32)

        shortest_x = torch.minimum(
            absolute_x,
            width - absolute_x,
        ).to(torch.float32)

        # Normalize each shortest distance approximately into [0, 1].
        normalized_y = shortest_y / max(
            float(height) / 2.0,
            1.0,
        )

        normalized_x = shortest_x / max(
            float(width) / 2.0,
            1.0,
        )

        normalized_radius = torch.sqrt(
            normalized_y.square()
            + normalized_x.square()
        ) / math.sqrt(2.0)

        relative_features = torch.stack(
            [
                angle_y.sin(),
                angle_y.cos(),
                angle_x.sin(),
                angle_x.cos(),
                normalized_y,
                normalized_x,
                normalized_radius,
            ],
            dim=-1,
        )

        return relative_features.to(
            dtype=dtype,
        )

    def forward(
        self,
        height: int,
        width: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Return the per-head bias tensor for the requested grid, device and dtype."""
        parameter_dtype = (
            self.relative_bias_network[0]
            .weight
            .dtype
        )

        relative_features = self._relative_features(
            height=height,
            width=width,
            device=device,
            dtype=parameter_dtype,
        )

        # Map seven relative features to one bias per head.
        bias = self.relative_bias_network(
            relative_features
        )

        # Move the head axis first and broadcast over batches.
        bias = bias.permute(
            2,
            0,
            1,
        ).unsqueeze(0)

        return bias.to(
            dtype=dtype,
        )

# Spatial attention with toroidal RoPE and periodic relative bias
class SpatialMSA(nn.Module):
    """Map a periodic lattice feature tensor to a spatial attention tensor of the same shape.

    This module combines:

        1. circular depthwise local context extraction;
        2. pointwise QKV projection;
        3. QK normalization;
        4. toroidal two-dimensional RoPE;
        5. learned periodic relative-position bias;
        6. scaled dot-product attention.

    The outer ResnetBlock remains responsible for the residual connection.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        qkv_bias: bool = False,
        attention_dropout: float = 0.0,
        padding_mode: str = "circular",
        relative_bias_hidden_dim: int = 64,
    ) -> None:
        """Configure attention projections, periodic bias, padding and dropout for the
        requested heads.
        """
        super().__init__()

        if channels <= 0:
            raise ValueError(
                f"channels must be positive, got {channels}."
            )

        if num_heads <= 0:
            raise ValueError(
                f"num_heads must be positive, got {num_heads}."
            )

        if channels % num_heads != 0:
            raise ValueError(
                f"channels ({channels}) must be divisible by "
                f"num_heads ({num_heads})."
            )

        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.attention_dropout = attention_dropout

        if self.head_dim % 4 != 0:
            raise ValueError(
                "The attention head dimension must be divisible by 4 "
                "for two-dimensional toroidal RoPE. "
                f"Received channels={channels}, num_heads={num_heads}, "
                f"head_dim={self.head_dim}."
            )

        self.local_context = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=3,
            padding=1,
            padding_mode=padding_mode,
            groups=channels,
            bias=False,
        )

        # The pointwise projection groups channels as [Q | K | V].
        self.qkv_projection = nn.Conv2d(
            in_channels=channels,
            out_channels=3 * channels,
            kernel_size=1,
            bias=qkv_bias,
        )

        self.q_norm = nn.RMSNorm(
            self.head_dim,
            eps=1e-6,
        )

        self.k_norm = nn.RMSNorm(
            self.head_dim,
            eps=1e-6,
        )

        self.toroidal_rope = ToroidalRoPE2D(
            head_dim=self.head_dim,
        )

        self.periodic_relative_bias = (
            PeriodicRelativePositionBias2D(
                num_heads=num_heads,
                hidden_dim=relative_bias_hidden_dim,
            )
        )

        self.output_projection = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=1,
            bias=True,
        )

    def _to_attention_tokens(
        self,
        tensor: Tensor,
        *,
        batch_size: int,
        height: int,
        width: int,
    ) -> Tensor:
        """Reshape the input tensor into per-head tokens for the specified batch and spatial
        dimensions.
        """
        num_tokens = height * width

        # Flatten spatial sites into tokens in row-major order.
        return (
            tensor
            .reshape(
                batch_size,
                self.num_heads,
                self.head_dim,
                height,
                width,
            )
            .permute(
                0,
                1,
                3,
                4,
                2,
            )
            .contiguous()
            .reshape(
                batch_size,
                self.num_heads,
                num_tokens,
                self.head_dim,
            )
        )

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        """Return projected attention features for x with the original spatial dimensions."""
        if x.ndim != 4:
            raise ValueError(
                "x must have shape (B, C, H, W), "
                f"but received {tuple(x.shape)}."
            )

        batch_size, channels, height, width = x.shape

        if channels != self.channels:
            raise ValueError(
                f"Expected {self.channels} channels, "
                f"but received {channels}."
            )

        context = self.local_context(x)

        q, k, v = self.qkv_projection(
            context
        ).chunk(
            chunks=3,
            dim=1,
        )

        q = self._to_attention_tokens(
            q,
            batch_size=batch_size,
            height=height,
            width=width,
        )

        k = self._to_attention_tokens(
            k,
            batch_size=batch_size,
            height=height,
            width=width,
        )

        v = self._to_attention_tokens(
            v,
            batch_size=batch_size,
            height=height,
            width=width,
        )

        # Normalize queries and keys before applying the norm-preserving rotation.
        q = self.q_norm(q)
        k = self.k_norm(k)

        q, k = self.toroidal_rope(
            q=q,
            k=k,
            height=height,
            width=width,
        )

        # Broadcast the per-head relative bias over the batch.
        attention_bias = self.periodic_relative_bias(
            height=height,
            width=width,
            device=x.device,
            dtype=q.dtype,
        )

        dropout_probability = (
            self.attention_dropout
            if self.training
            else 0.0
        )

        attention_output = (
            F.scaled_dot_product_attention(
                query=q,
                key=k,
                value=v,
                attn_mask=attention_bias,
                dropout_p=dropout_probability,
                is_causal=False,
            )
        )

        attention_output = (
            attention_output
            .reshape(batch_size,self.num_heads,height,width,self.head_dim,)
            .permute(0,1,4,2,3).contiguous().reshape(batch_size,channels,height,width,)
        )

        # ResnetBlock applies the gate and adds the residual.
        return self.output_projection(
            attention_output
        )


class Mlp(nn.Module):
    """Transform the channels at each site with a pair of 1 x 1 convolutions."""
    def __init__(
        self,
        in_channels: int,
        hidden_channels: Optional[int] = None,
        out_channels: Optional[int] = None,
        act_layer: Optional[nn.Module] = None,
        bias: bool = True,
        drop: float = 0.0,
    ):
        """Build the channel projections with the selected widths, activation, bias and
        dropout.
        """
        super().__init__()
        out_channels = out_channels or in_channels
        hidden_channels = hidden_channels or in_channels * 4
        self.pw_conv1 = nn.Conv2d(in_channels, hidden_channels, 1, bias=bias)
        self.act = act_layer if act_layer is not None else nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.pw_conv2 = nn.Conv2d(hidden_channels, out_channels, 1, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        """Return the projected features of x with spatial dimensions unchanged."""
        x = self.pw_conv1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.pw_conv2(x)
        return x

class ResnetBlock(nn.Module):
    """Map spatial features and a condition embedding to a residual feature map of the same
    shape.

    The first residual branch performs either periodic depthwise convolution or
    global periodic self-attention. The second branch is a per-site channel MLP.
    Both branches use adaptive RMS normalization and zero-initialized residual
    gates. Consequently, each block starts as an identity map.
    """
    def __init__(
            self,
            channels: int,
            emb_dim: int,
            attention: bool = False,
            num_heads: int = 8,
            dropout: float = 0.0,
            padding_mode: str = "circular",
    ):
        """Configure conditional residual branches with convolution or attention and the given
        dropout.
        """
        super().__init__()
        self.channels = channels
        self.emb_dim = emb_dim
        self.use_attention = attention

        self.norm1 = RMSNorm2d(num_features=channels, eps=1e-6, elementwise_affine=False)

        if self.use_attention:
            self.attn_or_conv = SpatialMSA(
                channels=self.channels,
                num_heads=num_heads,
                qkv_bias=False,
                attention_dropout=0.0,
                padding_mode=padding_mode,
            )
        else:
            self.attn_or_conv = nn.Conv2d(
                in_channels=channels,
                out_channels=channels,
                kernel_size=3, padding=1,
                padding_mode=padding_mode,
                groups=channels
            )

        self.norm2 = RMSNorm2d(num_features=channels, eps=1e-6, elementwise_affine=False)
        self.mlp = Mlp(
            channels,
            act_layer=nn.GELU(approximate="tanh"),
            drop=dropout,
        )

        modulation_dim = channels * 6
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_dim, modulation_dim, bias=True)
        )
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.adaLN_modulation[-1].weight)

    def forward(self, x: Tensor, emb: Tensor) -> Tensor:
        """Return the residual features of x after modulation and gating by emb."""
        shift1, scale1, gate1, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(emb).chunk(6, dim=1)
        h_pre = self.norm1(x)
        h_pre = modulate(h_pre, shift1, scale1)
        h_processed = self.attn_or_conv(h_pre)
        h = x + gate1.unsqueeze(-1).unsqueeze(-1) * h_processed
        h_mlp = self.norm2(h)
        h_mlp = modulate(h_mlp, shift_mlp, scale_mlp)
        h_mlp = self.mlp(h_mlp)
        return h + gate_mlp.unsqueeze(-1).unsqueeze(-1) * h_mlp


class ConditionalChannelProjection(nn.Module):
    """Project conditioned RMS-normalized features to new channels with a 1 x 1 convolution."""
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            emb_dim: int,
    ):
        """Build a projection from in_channels to out_channels conditioned on vectors of width
        emb_dim.
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.norm = RMSNorm2d(num_features=in_channels, eps=1e-6, elementwise_affine=False)
        modulation_dim = in_channels * 2
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_dim, modulation_dim, bias=True)
        )
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.act = nn.SELU()

    def forward(self, x: Tensor, emb: Tensor) -> Tensor:
        """Return x normalized, modulated by emb and projected to the output channels."""
        shift, scale = self.adaLN_modulation(emb).chunk(2, dim=1)
        x = modulate(self.norm(x), shift, scale)
        return self.act(self.conv(x))


class FinalLayer(nn.Module):
    """Map the final features and condition embedding to per-site logits.

    For CatFlow, ``out_channels`` should equal the number of categorical spin
    states. No softmax is applied here because training losses expect logits.
    """
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            emb_dim: int,
            padding_mode: str = "circular",
    ):
        """Configure the conditioned output convolution with the requested channels and
        padding.
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.norm = RMSNorm2d(num_features=in_channels, eps=1e-6, elementwise_affine=False)
        modulation_dim = in_channels * 2
        self.adaLN_modulation = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim, bias=True),
            nn.SiLU(),
            nn.Linear(4 * emb_dim, modulation_dim, bias=True)
        )
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        self.act = nn.SELU()
        self.conv_out = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            padding=1, padding_mode=padding_mode
        )

    def forward(self, x: Tensor, emb: Tensor) -> Tensor:
        """Return per-site logits for x conditioned on emb."""
        shift, scale = self.adaLN_modulation(emb).chunk(2, dim=1)
        x = modulate(self.norm(x), shift, scale)
        return self.conv_out(self.act(x))


class ConditionalDownsample(nn.Module):
    """Convert a feature map and condition embedding to a lower-resolution feature map.

    The module first applies a periodic depthwise convolution, then projects to
    ``out_channels / scale_factor^2`` channels, and finally uses
    ``PixelUnshuffle``. The final output shape is

        (B, out_channels, H / scale_factor, W / scale_factor).

    PixelUnshuffle is information-preserving, but it does not preserve exact
    equivariance to translations smaller than ``scale_factor``.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        emb_dim: int,
        scale_factor: int = 2,
        padding_mode: str = "circular",
    ):
        """Build a conditioned projection and pixel unshuffle for the requested scale_factor."""
        super().__init__()

        if scale_factor <= 0:
            raise ValueError(
                f"scale_factor must be positive, got {scale_factor}."
            )

        channel_factor = scale_factor ** 2

        if out_channels % channel_factor != 0:
            raise ValueError(
                "out_channels must be divisible by scale_factor**2 so that "
                "PixelUnshuffle produces exactly the requested channel count. "
                f"Received out_channels={out_channels}, "
                f"scale_factor={scale_factor}."
            )

        self.scale_factor = scale_factor

        self.dw_conv = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            padding=1,
            padding_mode=padding_mode,
            groups=in_channels,
        )

        self.channel_proj = ConditionalChannelProjection(
            in_channels,
            out_channels // channel_factor,
            emb_dim,
        )

        self.pixel_unshuffle = nn.PixelUnshuffle(scale_factor)

    def forward(self, x: Tensor, emb: Tensor) -> Tensor:
        """Return the features of x conditioned on emb and downsampled along both spatial axes."""
        x = self.dw_conv(x)
        x = self.channel_proj(x, emb)
        return self.pixel_unshuffle(x)


class ConditionalUpsample(nn.Module):
    """Convert a feature map and condition embedding to a higher-resolution feature map."""
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        emb_dim: int,
        scale_factor: int = 2,
    ):
        """Set up channel projection and pixel shuffle for the requested scale_factor."""
        super().__init__()
        self.scale_factor = scale_factor

        self.channel_proj = ConditionalChannelProjection(
            in_channels, out_channels * (scale_factor ** 2), emb_dim
        )
        self.pixel_shuffle = nn.PixelShuffle(scale_factor)
        self.act = nn.SiLU()

    def forward(self, x: Tensor, emb: Tensor) -> Tensor:
        """Return the features of x conditioned on emb and upsampled along both spatial axes."""
        return self.act(self.pixel_shuffle(self.channel_proj(x, emb)))


def lecun_init(module: nn.Module) -> None:
    """Initialize convolution weights in module in place using LeCun normal initialization."""
    if isinstance(module, nn.Conv2d):
        fan_in = init._calculate_correct_fan(module.weight, mode="fan_in")
        std = 1.0 / math.sqrt(fan_in)
        init.normal_(module.weight, mean=0.0, std=std)
        if module.bias is not None:
            init.zeros_(module.bias)


class ConditionFusionMLP(nn.Module):
    """Fuse time and condition vectors into a single embedding for each sample.

    Suppose there are S input embeddings, each with dimension D:

        embeddings = [e_1, e_2, ..., e_S]

    Each embedding has shape:

        (B, D)

    The embeddings are concatenated into:

        (B, S * D)

    and projected back to:

        (B, D)
    """

    def __init__(
        self,
        emb_dim: int,
        num_embeddings: int,
        hidden_multiplier: int = 4,
        dropout: float = 0.0,
    ):
        """Build the fusion network for num_embeddings vectors of width emb_dim with the given
        dropout.
        """
        super().__init__()

        if emb_dim <= 0:
            raise ValueError(
                f"emb_dim must be positive, got {emb_dim}."
            )

        if num_embeddings <= 0:
            raise ValueError(
                "num_embeddings must be positive, "
                f"got {num_embeddings}."
            )

        self.emb_dim = emb_dim
        self.num_embeddings = num_embeddings
        self.input_dim = emb_dim * num_embeddings
        self.output_dim = emb_dim

        hidden_dim = hidden_multiplier * emb_dim

        self.fusion = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(
                in_features=self.input_dim,
                out_features=hidden_dim,
                bias=True,
            ),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(
                in_features=hidden_dim,
                out_features=self.output_dim,
                bias=True,
            ),
        )

    def forward(
        self,
        embeddings: Sequence[Tensor],
    ) -> Tensor:
        """Concatenate embeddings and return a single learned vector per sample."""
        if len(embeddings) != self.num_embeddings:
            raise ValueError(
                f"Expected {self.num_embeddings} embeddings, "
                f"but received {len(embeddings)}."
            )

        reference_shape = embeddings[0].shape

        if len(reference_shape) != 2:
            raise ValueError(
                "Each embedding must have shape (B, D), "
                f"but received {reference_shape}."
            )

        batch_size, embedding_dim = reference_shape

        if embedding_dim != self.emb_dim:
            raise ValueError(
                f"Expected embedding dimension {self.emb_dim}, "
                f"but received {embedding_dim}."
            )

        for index, embedding in enumerate(embeddings):
            if embedding.shape != reference_shape:
                raise ValueError(
                    "All embeddings must have identical shapes. "
                    f"Embedding 0 has shape {reference_shape}, "
                    f"but embedding {index} has shape "
                    f"{tuple(embedding.shape)}."
                )

        concatenated_embedding = torch.cat(
            embeddings,
            dim=-1,
        )

        expected_shape = (
            batch_size,
            self.num_embeddings * self.emb_dim,
        )

        if concatenated_embedding.shape != expected_shape:
            raise RuntimeError(
                "Unexpected concatenated embedding shape. "
                f"Expected {expected_shape}, but received "
                f"{tuple(concatenated_embedding.shape)}."
            )

        return self.fusion(
            concatenated_embedding
        )


class FlowUNet(nn.Module):
    """Predict per-site category logits from a lattice state, flow time and optional
    conditions.

    The network accepts a simplex-valued lattice state ``x_t`` and conditions
    its residual blocks on flow time and optional scalar physical parameters.
    Depending on the resolution level, a block uses either periodic depthwise
    convolution or periodic global self-attention.

    Encoder and decoder features are fused using residual concatenation:

        h_fused = h_up + projection(concat(h_up, h_skip))

    This fusion preserves the decoder pathway while allowing the model to learn
    how much encoder information should be injected at each resolution.

    Attributes:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        model_channels: Base number of feature channels.
        num_levels: Number of encoder and decoder resolution levels.
        start_attn_level: First resolution level that uses attention.
        num_blocks: Number of residual blocks per resolution level.
        emb_dim: Dimension of the time and condition embeddings.
        num_conditions: Number of scalar conditions excluding flow time.
    """

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 2,
        model_channels: int = 32,
        downsample_out_ch_mult: Sequence[int] = (1, 2, 4),
        start_attn_level: Optional[int] = None,
        num_blocks: int = 1,
        dropout: float = 0.1,
        num_heads: int = 8,
        num_conditions: int = 1,
        emb_dim: Optional[int] = None,
        padding_mode: str = "circular",
    ):
        """Initialize the FlowUNet model.

        Args:
            in_channels:
                Number of categorical input channels. For one-hot binary Ising
                spins, use ``2``. For a q-state Potts model, use ``q``.

            out_channels:
                Number of endpoint logits per lattice site. CatFlow normally
                requires this to equal the number of categorical states.

            model_channels:
                Base number of channels used by the network.

            downsample_out_ch_mult:
                Channel multipliers for the encoder levels and bottleneck.
                The final element specifies the bottleneck multiplier.

                For example:

                    (1, 2, 4, 8)

                gives three encoder levels and one bottleneck level.

            start_attn_level:
                First encoder resolution that uses attention. ``None`` selects
                bottleneck-only attention, which is the safer default because
                global attention and relative bias scale quadratically with the
                number of spatial tokens. Setting ``0`` enables attention at
                every encoder/decoder resolution.

            num_blocks:
                Number of residual blocks per encoder and decoder level.

            dropout:
                Dropout probability used inside the residual-block MLP.

            num_heads:
                Number of self-attention heads.

            num_conditions:
                Number of scalar conditional inputs excluding flow time.

            emb_dim:
                Dimension of time and conditional embeddings. If omitted, it
                defaults to ``model_channels``.

            padding_mode:
                Padding mode for spatial convolutions. ``"circular"`` is
                appropriate for periodic lattice boundary conditions.
        """
        super().__init__()

        if len(downsample_out_ch_mult) < 2:
            raise ValueError(
                "downsample_out_ch_mult must contain at least one encoder "
                "multiplier and one bottleneck multiplier."
            )

        if model_channels <= 0:
            raise ValueError(
                f"model_channels must be positive, got {model_channels}."
            )

        if num_blocks <= 0:
            raise ValueError(
                f"num_blocks must be positive, got {num_blocks}."
            )

        if num_heads <= 0:
            raise ValueError(
                f"num_heads must be positive, got {num_heads}."
            )

        if num_conditions < 0:
            raise ValueError(
                f"num_conditions must be non-negative, got {num_conditions}."
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.model_channels = model_channels
        self.downsample_out_ch_mult = tuple(downsample_out_ch_mult)

        if any(
            not isinstance(multiplier, int) or multiplier <= 0
            for multiplier in downsample_out_ch_mult
        ):
            raise ValueError(
                "Every channel multiplier must be a positive integer, but "
                f"received {tuple(downsample_out_ch_mult)}."
            )

        self.num_levels = len(downsample_out_ch_mult) - 1
        self.encoder_channel_mults = tuple(downsample_out_ch_mult[:-1])
        self.bottleneck_channel_mult = downsample_out_ch_mult[-1]

        # conv_in outputs exactly model_channels, so the first encoder level
        # must also contain model_channels channels.
        if self.encoder_channel_mults[0] != 1:
            raise ValueError(
                "The first encoder channel multiplier must be 1 because "
                "conv_in outputs model_channels channels. "
                f"Received {tuple(downsample_out_ch_mult)}."
            )

        if start_attn_level is None:
            start_attn_level = self.num_levels

        if not 0 <= start_attn_level <= self.num_levels:
            raise ValueError(
                "start_attn_level must satisfy "
                f"0 <= start_attn_level <= {self.num_levels}, "
                f"but got {start_attn_level}."
            )

        self.start_attn_level = start_attn_level
        self.num_blocks = num_blocks
        self.dropout = dropout
        self.num_heads = num_heads
        self.padding_mode = padding_mode
        self.num_conditions = num_conditions

        # Time and condition embeddings
        emb_dim = emb_dim or model_channels

        if emb_dim % 2 != 0:
            emb_dim += 1

        self.emb_dim = emb_dim

        self.time_embedder = SinusoidalPosEmb(
            embedding_dim=self.emb_dim,
            factor=100,
        )

        self.time_mlp_embedder = MLPEmbedder(
            in_dim=self.emb_dim,
        )

        if self.num_conditions > 0:
            self.cond_pos_embedders = nn.ModuleList(
                [
                    SinusoidalPosEmb(self.emb_dim)
                    for _ in range(self.num_conditions)
                ]
            )

            self.cond_mlp_embedders = nn.ModuleList(
                [
                    MLPEmbedder(self.emb_dim)
                    for _ in range(self.num_conditions)
                ]
            )

            self.condition_fuser = ConditionFusionMLP(
                emb_dim=self.emb_dim,
                num_embeddings=self.num_conditions + 1,
                hidden_multiplier=4,
                dropout=0.0,
            )

        # Shared residual-block arguments
        resnet_block_args = {
            "emb_dim": self.emb_dim,
            "num_heads": num_heads,
            "dropout": dropout,
            "padding_mode": padding_mode,
        }

        # Input projection
        self.conv_in = nn.Conv2d(
            in_channels=in_channels,
            out_channels=model_channels,
            kernel_size=3,
            padding=1,
            padding_mode=padding_mode,
        )

        # Encoder
        self.down_blocks = nn.ModuleList()
        self.down_samplers = nn.ModuleList()

        skip_channels = []

        # One entry per encoder level. The final multiplier in
        # downsample_out_ch_mult is reserved for the bottleneck.
        channel_schedule = [
            model_channels * multiplier
            for multiplier in self.encoder_channel_mults
        ]

        bottleneck_channels = (
            model_channels * self.bottleneck_channel_mult
        )

        for level_index in range(self.num_levels):
            current_channels = channel_schedule[level_index]

            if level_index < self.num_levels - 1:
                next_channels = channel_schedule[level_index + 1]
            else:
                next_channels = bottleneck_channels

            use_attention = (
                level_index >= self.start_attn_level
            )

            level_blocks = nn.ModuleList(
                [
                    ResnetBlock(
                        channels=current_channels,
                        attention=use_attention,
                        **resnet_block_args,
                    )
                    for _ in range(num_blocks)
                ]
            )

            self.down_blocks.append(level_blocks)

            skip_channels.append(current_channels)

            self.down_samplers.append(
                ConditionalDownsample(
                    in_channels=current_channels,
                    out_channels=next_channels,
                    emb_dim=self.emb_dim,
                    padding_mode=padding_mode,
                )
            )

        # Bottleneck
        use_middle_attention = (
            self.num_levels >= self.start_attn_level
        )

        self.middle_blocks = nn.ModuleList(
            [
                ResnetBlock(
                    channels=bottleneck_channels,
                    attention=use_middle_attention,
                    **resnet_block_args,
                ),
                ResnetBlock(
                    channels=bottleneck_channels,
                    attention=use_middle_attention,
                    **resnet_block_args,
                ),
            ]
        )

        current_channels = bottleneck_channels

        # Decoder
        self.up_blocks = nn.ModuleList()
        self.up_samplers = nn.ModuleList()

        # Normalize the two branches separately before fusion.
        self.up_norms = nn.ModuleList()
        self.skip_norms = nn.ModuleList()

        # Map concatenated features from 2C channels back to C channels.
        self.skip_fusion_projections = nn.ModuleList()

        for level_index in reversed(range(self.num_levels)):
            target_channels = skip_channels.pop()

            self.up_samplers.append(
                ConditionalUpsample(
                    in_channels=current_channels,
                    out_channels=target_channels,
                    emb_dim=self.emb_dim,
                    scale_factor=2,
                )
            )

            self.up_norms.append(
                RMSNorm2d(
                    num_features=target_channels,
                    eps=1e-6,
                    elementwise_affine=True,
                )
            )

            self.skip_norms.append(
                RMSNorm2d(
                    num_features=target_channels,
                    eps=1e-6,
                    elementwise_affine=True,
                )
            )

            self.skip_fusion_projections.append(
                nn.Sequential(
                    RMSNorm2d(
                        num_features=2 * target_channels,
                        eps=1e-6,
                        elementwise_affine=False,
                    ),
                    nn.Conv2d(
                        in_channels=2 * target_channels,
                        out_channels=target_channels,
                        kernel_size=1,
                        bias=True,
                    ),
                )
            )

            use_attention = (
                level_index >= self.start_attn_level
            )

            level_blocks = nn.ModuleList(
                [
                    ResnetBlock(
                        channels=target_channels,
                        attention=use_attention,
                        **resnet_block_args,
                    )
                    for _ in range(num_blocks)
                ]
            )

            self.up_blocks.append(level_blocks)
            current_channels = target_channels

        # Output layer
        self.final_layer = FinalLayer(
            in_channels=current_channels,
            out_channels=out_channels,
            emb_dim=self.emb_dim,
            padding_mode=padding_mode,
        )

        # Initialization
        self.apply(lecun_init)

        # Zero initialization makes skip fusion an identity map on the decoder stream.
        for fusion_projection in self.skip_fusion_projections:
            fusion_conv = fusion_projection[-1]

            nn.init.zeros_(fusion_conv.weight)

            if fusion_conv.bias is not None:
                nn.init.zeros_(fusion_conv.bias)

    @staticmethod
    def _prepare_scalar_input(
        value: Tensor,
        batch_size: int,
        name: str,
    ) -> Tensor:
        """Convert a scalar or batch-wise scalar tensor to shape ``(B,)``."""
        value = value.flatten()

        if value.numel() == 1:
            return value.expand(batch_size)

        if value.numel() != batch_size:
            raise ValueError(
                f"{name} must contain either one scalar or {batch_size} "
                f"batch values, but got shape {tuple(value.shape)}."
            )

        return value

    def forward(
        self,
        x: Tensor,
        time: Tensor,
        conditions: Optional[Sequence[Tensor]] = None,
    ) -> Tensor:
        """Apply the conditional U-Net.

        Args:
            x:
                Input tensor of shape ``(B, C, H, W)``.

            time:
                Flow-time tensor containing either one scalar or ``B`` values.

            conditions:
                Optional sequence of scalar condition tensors. Each tensor must
                contain either one scalar or ``B`` values.

        Returns:
            Per-site logits with shape ``(B, out_channels, H, W)``. Apply
            ``softmax(dim=1)`` outside the model when CatFlow probabilities are
            required for ODE velocity construction.
        """
        if x.ndim != 4:
            raise ValueError(
                "x must have shape (B, C, H, W), "
                f"but got shape {tuple(x.shape)}."
            )

        batch_size, input_channels, height, width = x.shape

        if input_channels != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, "
                f"but received {input_channels}."
            )

        total_downsampling_factor = 2 ** self.num_levels

        if (
            height % total_downsampling_factor != 0
            or width % total_downsampling_factor != 0
        ):
            raise ValueError(
                f"Input height and width ({height}, {width}) must be "
                f"divisible by the total downsampling factor "
                f"{total_downsampling_factor}."
            )

        # Time embedding
        time = self._prepare_scalar_input(
            value=time,
            batch_size=batch_size,
            name="time",
        ).to(
            device=x.device,
            dtype=x.dtype,
        )

        time_embedding = self.time_embedder(time)
        time_embedding = self.time_mlp_embedder(time_embedding)

        # Condition embedding
        if self.num_conditions > 0:
            if conditions is None:
                raise ValueError(
                    f"Expected {self.num_conditions} conditions, but got none."
                )

            if len(conditions) != self.num_conditions:
                raise ValueError(
                    f"Expected {self.num_conditions} conditions, "
                    f"but got {len(conditions)}."
                )

            condition_sequence = [time_embedding]

            for condition_index, condition_tensor in enumerate(conditions):
                prepared_condition = self._prepare_scalar_input(
                    value=condition_tensor,
                    batch_size=batch_size,
                    name=f"conditions[{condition_index}]",
                ).to(
                    device=x.device,
                    dtype=x.dtype,
                )

                condition_embedding = self.cond_pos_embedders[
                    condition_index
                ](
                    prepared_condition
                )

                condition_embedding = self.cond_mlp_embedders[
                    condition_index
                ](
                    condition_embedding
                )

                condition_sequence.append(condition_embedding)

            final_embedding = self.condition_fuser(
                condition_sequence
            )

        else:
            if conditions is not None and len(conditions) > 0:
                raise ValueError(
                    "The model was initialized with num_conditions=0, "
                    "but conditional inputs were provided."
                )

            final_embedding = time_embedding

        # Encoder
        skip_features = []
        hidden = self.conv_in(x)

        for level_index in range(self.num_levels):
            for block in self.down_blocks[level_index]:
                hidden = block(
                    hidden,
                    final_embedding,
                )

            skip_features.append(hidden)

            hidden = self.down_samplers[level_index](
                hidden,
                final_embedding,
            )

        # Bottleneck
        for block in self.middle_blocks:
            hidden = block(
                hidden,
                final_embedding,
            )

        # Decoder with residual concatenation skip fusion
        for level_index in range(self.num_levels):
            hidden_up = self.up_samplers[level_index](
                hidden,
                final_embedding,
            )

            skip_feature = skip_features.pop()

            if hidden_up.shape != skip_feature.shape:
                raise RuntimeError(
                    "Upsampled decoder feature and encoder skip feature must "
                    "have identical shapes before fusion, but got "
                    f"{tuple(hidden_up.shape)} and "
                    f"{tuple(skip_feature.shape)}."
                )

            hidden_up = self.up_norms[level_index](
                hidden_up
            )

            skip_feature = self.skip_norms[level_index](
                skip_feature
            )

            fusion_input = torch.cat(
                [
                    hidden_up,
                    skip_feature,
                ],
                dim=1,
            )

            fusion_update = self.skip_fusion_projections[
                level_index
            ](
                fusion_input
            )

            # Residual fusion: hidden_up + P([hidden_up, skip_feature]).
            hidden = hidden_up + fusion_update

            for block in self.up_blocks[level_index]:
                hidden = block(
                    hidden,
                    final_embedding,
                )

        if skip_features:
            raise RuntimeError(
                "Internal decoder error: not all encoder skip features "
                "were consumed."
            )

        return self.final_layer(
            hidden,
            final_embedding,
        )

# Minimal verification suite
class TestPeriodicCatFlowUNet(unittest.TestCase):
    """Fast structural tests; these do not validate physical observables."""

    def setUp(self):
        """Seed PyTorch and select the test device."""
        torch.manual_seed(7)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def test_spatial_attention_shape_and_gradient(self):
        """Check that attention preserves the test input shape and propagates gradients."""
        module = SpatialMSA(
            channels=32,
            num_heads=8,
            attention_dropout=0.0,
        ).to(self.device)

        x = torch.randn(
            2, 32, 8, 8,
            device=self.device,
            requires_grad=True,
        )

        output = module(x)
        self.assertEqual(output.shape, x.shape)

        output.square().mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_spatial_attention_cyclic_translation_equivariance(self):
        """Check that cyclic shifts of the test input produce matching output shifts."""
        module = SpatialMSA(
            channels=32,
            num_heads=8,
            attention_dropout=0.0,
        ).to(self.device).eval()

        x = torch.randn(1, 32, 8, 8, device=self.device)
        shifts = (1, 3)

        with torch.no_grad():
            shifted_input_output = module(
                torch.roll(x, shifts=shifts, dims=(-2, -1))
            )
            shifted_original_output = torch.roll(
                module(x),
                shifts=shifts,
                dims=(-2, -1),
            )

        torch.testing.assert_close(
            shifted_input_output,
            shifted_original_output,
            rtol=1e-5,
            atol=1e-5,
        )

    def test_channel_schedule_and_forward_shape(self):
        """Check the channel schedule and output dimensions on a test batch."""
        model = FlowUNet(
            in_channels=2,
            out_channels=2,
            model_channels=32,
            downsample_out_ch_mult=(1, 2, 4, 8),
            start_attn_level=3,
            num_blocks=1,
            num_heads=8,
            num_conditions=1,
        ).to(self.device)

        encoder_channels = [
            level_blocks[0].channels
            for level_blocks in model.down_blocks
        ]

        self.assertEqual(encoder_channels, [32, 64, 128])
        self.assertEqual(model.middle_blocks[0].channels, 256)

        x = torch.randn(2, 2, 32, 32, device=self.device)
        time = torch.rand(2, device=self.device)
        inverse_temperature = torch.rand(2, device=self.device)

        with torch.no_grad():
            logits = model(
                x,
                time,
                conditions=[inverse_temperature],
            )

        self.assertEqual(logits.shape, (2, 2, 32, 32))

    def test_invalid_downsample_channel_count(self):
        """Check that an invalid downsampling channel count raises an error."""
        with self.assertRaisesRegex(
            ValueError,
            "out_channels must be divisible",
        ):
            ConditionalDownsample(
                in_channels=8,
                out_channels=10,
                emb_dim=16,
                scale_factor=2,
            )


if __name__ == "__main__":
    unittest.main()