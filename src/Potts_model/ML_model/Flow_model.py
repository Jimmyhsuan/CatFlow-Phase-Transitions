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
    """Applies a learned affine transformation to the input tensor.

    This function is used for Adaptive LayerNorm (adaLN), where the input
    tensor x is modulated by a shift and a scale vector derived from an
    embedding (e.g., a time embedding).

    Args:
        x: The input tensor. 4D (B, C, H, W).
        shift: The shift vector, broadcastable to x.
        scale: The scale vector, broadcastable to x.

    Returns:
        The modulated tensor.
    """
    return x * (1 + scale.unsqueeze(-1).unsqueeze(-1)) + shift.unsqueeze(-1).unsqueeze(-1)


class RMSNorm2d(nn.Module):
    """Return the feature map after channel-wise RMS normalization at each site.

    This normalization is applied across the channel dimension of a 4D tensor.

    Attributes:
        eps: A small value added to the denominator for numerical stability.
        elementwise_affine: If True, this module has learnable per-channel
            affine parameters.
        scale: The learnable per-channel scaling parameter.
    """
    def __init__(self, num_features: int, eps: float = 1e-6, elementwise_affine: bool = True):
        """Initializes the RMSNorm2d module.

        Args:
            num_features: The number of channels in the input tensor.
            eps: A value added to the denominator for numerical stability.
            elementwise_affine: A boolean value that when set to True, this
                module has learnable per-channel affine parameters.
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

    Attributes:
        embedding_dim: The dimension of the embedding.
        max_period: The maximum period of the sinusoidal functions.
        factor: A scaling factor for the input before embedding.
    """
    def __init__(self, embedding_dim: int, max_period: int = 10000, factor: float = 1.0):
        """Initializes the SinusoidalPosEmb module.

        Args:
            embedding_dim: The desired dimension of the embedding.
            max_period: The maximum period for the sinusoidal functions.
            factor: A multiplicative factor applied to the input tensor.
        """
        super().__init__()
        if not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be a positive integer, got {embedding_dim}")
        # Each frequency needs a sine and a cosine channel.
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
    """Transform each input vector with a two-layer MLP and return an embedding of the same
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


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dimensions of the input tensor.

    This function is a core component of Rotary Position Embedding. It splits the
    last dimension of the input tensor into two halves, negates the second half,
    and then concatenates them in a swapped order.

    Args:
        x (torch.Tensor): The input tensor. Can be of any shape, but the last
            dimension must be even.

    Returns:
        torch.Tensor: The tensor with half of its last dimension values rotated.
    """
    x_reshaped = x.reshape(*x.shape[:-1], -1, 2)
    x_rotated_pairs = torch.cat(
        [-x_reshaped[..., 1:], x_reshaped[..., :1]], dim=-1
    )
    return x_rotated_pairs.flatten(start_dim=-2)


class RoPE(nn.Module):
    """Rotate query and key vectors by their sequence positions."""
    def __init__(self, dim: int, base: int = 10000):
        """Register the rotary frequencies for an even feature width dim and frequency base."""
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"Dimension must be even for 1D RoPE, but got {dim}.")
        self.dim = dim
        self.base = base
        freqs = torch.arange(0, dim, 2, dtype=torch.float32) / dim
        inv_freq = 1.0 / (self.base**freqs)
        self.register_buffer("inv_freq", inv_freq)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the position-rotated query and key tensors (q, k)."""
        seq_len = q.shape[1]
        device = q.device
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.einsum("i,j->ij", positions, self.inv_freq)
        cos_vals = freqs.cos()
        sin_vals = freqs.sin()
        cos = cos_vals.repeat_interleave(2, dim=-1).unsqueeze(0)
        sin = sin_vals.repeat_interleave(2, dim=-1).unsqueeze(0)
        rotated_q = q * cos + rotate_half(q) * sin
        rotated_k = k * cos + rotate_half(k) * sin
        return rotated_q, rotated_k


class RoPEMixed(nn.Module):
    """Rotate spatial queries and keys using learned mixed-axis frequencies."""
    def __init__(self, dim: int):
        """Initialize two spatial frequencies per feature pair for width dim."""
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"Dimension must be even, but got {dim}")
        self.freqs = nn.Parameter(torch.randn(dim // 2, 2))

    def forward(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return q and k rotated by the learned spatial frequencies."""
        device = q.device
        H, W, D = q.shape[-3:]
        grid_y, grid_x = torch.meshgrid(
            torch.arange(H, device=device, dtype=self.freqs.dtype),
            torch.arange(W, device=device, dtype=self.freqs.dtype),
            indexing="ij",
        )
        positions_2d = torch.stack([grid_y.flatten(), grid_x.flatten()], dim=-1)
        theta_y = self.freqs[:, 0]
        theta_x = self.freqs[:, 1]
        angles = torch.einsum("n,d->nd", positions_2d[:, 0], theta_y) + torch.einsum(
            "n,d->nd", positions_2d[:, 1], theta_x
        )
        cos_vals = angles.cos()
        sin_vals = angles.sin()
        cos = cos_vals.repeat_interleave(2, dim=-1).reshape(H, W, D)
        sin = sin_vals.repeat_interleave(2, dim=-1).reshape(H, W, D)
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
        rotated_q = q * cos + rotate_half(q) * sin
        rotated_k = k * cos + rotate_half(k) * sin
        return rotated_q, rotated_k

class ConditionalMSAWithRoPE(nn.Module):
    """Fuse condition embeddings into a single vector per sample using multi-head attention and
    RoPE.
    """
    def __init__(self, dim: int, num_heads: int, seq_len: int, qkv_bias: bool = False):
        """Set up attention for seq_len embeddings of width dim with num_heads and optional QKV
        bias.
        """
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"Dimension ({dim}) must be divisible by num_heads ({num_heads}).")
        self.dim = dim
        self.num_heads = num_heads
        self.seq_len = seq_len
        self.head_dim = dim // num_heads
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.seq_expand_proj = nn.Linear(seq_len, dim,)
        self.qkv_projection = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.rope = RoPE(dim=self.head_dim)
        self.seq_combine_proj = nn.Linear(dim, 1, bias=False)

    def forward(self, embeddings: Sequence[torch.Tensor]) -> torch.Tensor:
        """Return one fused condition vector per sample from the input embeddings."""
        x = torch.stack(embeddings, dim=1)
        B, S, D = x.shape
        x = self.seq_expand_proj(x.permute(0, 2, 1))
        x = self.norm(x)
        qkv = self.qkv_projection(x.permute(0, 2, 1))
        qkv = qkv.reshape(B, self.dim, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q_orig_shape, k_orig_shape = q.shape, k.shape
        q_reshaped = q.reshape(B * self.num_heads, self.dim, self.head_dim)
        k_reshaped = k.reshape(B * self.num_heads, self.dim, self.head_dim)
        q_rot, k_rot = self.rope(q_reshaped, k_reshaped)
        q = q_rot.view(q_orig_shape)
        k = k_rot.view(k_orig_shape)
        attn_output = F.scaled_dot_product_attention(q, k, v)
        attn_output = attn_output.contiguous().view(B, D, self.dim)
        processed_sequence = self.seq_combine_proj(attn_output).squeeze(-1)
        return processed_sequence

class MSAWithRoPE(nn.Module):
    """Apply multi-head attention with mixed-axis RoPE and return a residual feature map."""
    def __init__(self,
                 channels: int,
                 num_heads: int = 4,
                 qkv_bias: bool = False,
                 padding_mode: str = "circular",
                 ):
        """Build spatial attention for channels with the specified heads, projection bias and
        padding.
        """
        super().__init__()
        assert channels % num_heads == 0, f"Channels ({channels}) must be divisible by num_heads ({num_heads})."
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // self.num_heads
        self.scale = self.head_dim**-0.5
        assert self.head_dim % 2 == 0, f"Head dimension ({self.head_dim}) must be even for RoPE-Mixed."
        self.qkv_projection = nn.Conv2d(
            in_channels=channels,
            out_channels=channels * 3,
            kernel_size=3, padding=1, bias=qkv_bias,
            padding_mode=padding_mode, groups=channels
        )
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.rope = RoPEMixed(dim=self.head_dim)

    def forward(self, x: Tensor) -> Tensor:
        """Return x plus the spatial attention output at each lattice site."""
        B, C, H, W = x.shape
        N = H * W
        qkv = self.qkv_projection(x).chunk(3, dim=1)
        q, k, v = map(lambda t: t.view(B, self.num_heads, self.head_dim, H, W), qkv)
        q_for_rope = self.q_norm(q.permute(0, 1, 3, 4, 2))
        k_for_rope = self.k_norm(k.permute(0, 1, 3, 4, 2))
        q_rotated, k_rotated = self.rope(q_for_rope, k_for_rope)
        q_attn = q_rotated.view(B, self.num_heads, N, self.head_dim)
        k_attn = k_rotated.view(B, self.num_heads, N, self.head_dim)
        v_attn = v.contiguous().view(B, self.num_heads, N, self.head_dim)
        out = F.scaled_dot_product_attention(q_attn, k_attn, v_attn)
        out = out.transpose(-1, -2).reshape(B, C, H, W)
        return x + out


class Mlp(nn.Module):
    """Transform channels independently at each site and return a new spatial feature map."""
    def __init__(
        self,
        in_channels: int,
        hidden_channels: Optional[int] = None,
        out_channels: Optional[int] = None,
        act_layer: nn.Module = nn.GELU(),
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
        self.act = act_layer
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
    """Return conditioned residual features using either convolution or attention."""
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
            self.attn_or_conv = MSAWithRoPE(
                channels=self.channels,
                num_heads=num_heads,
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
    """Map features and a condition embedding to a new channel width."""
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
    """Map the final features and condition embedding to per-site logits."""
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
    """Map conditioned features to a coarser grid with depthwise convolution and pixel
    unshuffle.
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
        self.scale_factor = scale_factor

        self.dw_conv = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=3, padding=1, padding_mode=padding_mode, groups=in_channels
        )
        self.channel_proj = ConditionalChannelProjection(
            in_channels, out_channels // (scale_factor ** 2), emb_dim
        )
        self.pixel_shuffle = nn.PixelUnshuffle(scale_factor)

    def forward(self, x: Tensor, emb: Tensor) -> Tensor:
        """Return the features of x conditioned on emb and downsampled along both spatial axes."""
        return self.pixel_shuffle(self.channel_proj(self.dw_conv(x), emb))


class ConditionalUpsample(nn.Module):
    """Map conditioned features to a finer grid using channel projection and pixel shuffle."""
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
    if isinstance(module, (nn.Conv2d,)):
        fan_in = init._calculate_correct_fan(module.weight, mode="fan_in")
        var = 1.0 / math.sqrt(fan_in)
        init.normal_(module.weight, 0.0, var)
        if module.bias is not None:
            init.zeros_(module.bias)


class FlowUNet(nn.Module):
    """Predict per-site category logits from a lattice state, flow time and optional
    conditions.

    This model implements a U-Net structure where the traditional ResNet blocks
    are replaced with blocks inspired by Diffusion Transformers. These blocks
    use adaptive layer normalization (adaLN) to condition on time and other
    embeddings, and can optionally replace convolutions with multi-head
    self-attention (MSAWithRoPE) at deeper levels of the network. It supports
    multiple conditional inputs, which are fused with the time embedding using
    another attention layer before being passed to the network blocks.

    Attributes:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels in the output tensor.
        model_channels (int): The base number of channels in the model.
        num_levels (int): The number of downsampling/upsampling levels.
        start_attn_level (int): The level at which to start using attention blocks.
        num_blocks (int): Number of ResnetBlocks per level.
        emb_dim (int): The dimension of the conditional embeddings.
        num_conditions (int): The number of expected conditional inputs.
    """
    def __init__(
            self,
            in_channels: int = 1,
            out_channels: int = 1,
            model_channels: int = 32,
            downsample_out_ch_mult: Sequence[int] = (2, 2, 4,),
            start_attn_level: int = 0,
            num_blocks: int = 1,
            dropout: float = 0.1,
            num_heads: int = 8,
            num_conditions: int = 1,
            emb_dim: Optional[int] = None,
            padding_mode: str = "circular",
    ):
        """Initializes the FlowUNet model.

        Args:
            in_channels: Number of channels in the input tensor.
            out_channels: Number of channels in the output tensor.
            model_channels: The base number of channels for the first convolution.
            downsample_out_ch_mult: A sequence of multipliers for the number of
                channels at each downsampling level and the bottleneck.
            start_attn_level: The downsampling level (0-indexed) at which to
                start using self-attention blocks instead of convolutions.
            num_blocks: The number of ResnetBlocks per resolution level.
            dropout: The dropout rate used in the MLP of the ResnetBlock.
            num_heads: The number of heads for the self-attention blocks.
            num_conditions: The number of conditional inputs the model expects,
                excluding the time embedding.
            emb_dim: The dimension for the time and conditional embeddings. If
                None, defaults to model_channels.
            padding_mode: The padding mode for all convolutions.

        Raises:
            ValueError: If downsample_out_ch_mult has fewer than two elements,
                or if start_attn_level or num_blocks are not positive.
        """
        super().__init__()
        if len(downsample_out_ch_mult) < 2:
            raise ValueError("downsample_out_ch_mult must have at least two elements.")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.model_channels = model_channels
        self.downsample_out_ch_mult = downsample_out_ch_mult
        self.num_levels = len(downsample_out_ch_mult) - 1
        self.encoder_channel_mults = downsample_out_ch_mult[:-1]
        self.bottleneck_channel_mult = downsample_out_ch_mult[-1]
        if start_attn_level < 0:
            raise ValueError(f"start_attn_level must be positive, got {start_attn_level}.")
        self.start_attn_level = start_attn_level
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}.")
        self.num_blocks = num_blocks
        self.dropout = dropout
        self.num_heads = num_heads
        self.padding_mode = padding_mode

        emb_dim = emb_dim or model_channels
        if emb_dim % 2 != 0: emb_dim += 1
        self.emb_dim = emb_dim
        self.time_embedder = SinusoidalPosEmb(self.emb_dim, factor=1000)
        self.time_mlp_embedders = MLPEmbedder(self.emb_dim)

        self.num_conditions = num_conditions
        if self.num_conditions > 0:
            self.cond_pos_embedders = nn.ModuleList([SinusoidalPosEmb(self.emb_dim) for _ in range(num_conditions)])
            self.cond_mlp_embedders = nn.ModuleList([MLPEmbedder(self.emb_dim) for _ in range(num_conditions)])
            self.mlp_msa = ConditionalMSAWithRoPE(self.emb_dim, num_heads, num_conditions + 1)

        resnet_block_args = {
            "emb_dim": self.emb_dim,
            "num_heads": num_heads,
            "dropout": dropout,
            "padding_mode": padding_mode,
        }

        self.conv_in = nn.Conv2d(in_channels, model_channels, 3, padding=1, padding_mode=padding_mode)

        self.down_blocks = nn.ModuleList()
        self.down_samplers = nn.ModuleList()
        skip_channels = []
        ch_schedule = [model_channels] + [model_channels * m for m in self.encoder_channel_mults]
        bottleneck_ch = model_channels * self.bottleneck_channel_mult

        for i in range(self.num_levels):
            current_level_channels = ch_schedule[i]

            if i < self.num_levels - 1:
                next_level_channels = ch_schedule[i + 1]
            else:
                next_level_channels = bottleneck_ch

            use_attention = i >= self.start_attn_level

            level_blocks = nn.ModuleList([
                ResnetBlock(channels=current_level_channels, attention=use_attention, **resnet_block_args)
                for _ in range(num_blocks)
            ])
            self.down_blocks.append(level_blocks)

            skip_channels.append(current_level_channels)
            self.down_samplers.append(ConditionalDownsample(
                in_channels=current_level_channels, out_channels=next_level_channels,
                emb_dim=self.emb_dim, padding_mode=padding_mode,
            ))

        use_middle_attention = self.num_levels >= self.start_attn_level
        self.middle_blocks = nn.ModuleList([
            ResnetBlock(channels=bottleneck_ch, attention=use_middle_attention, **resnet_block_args),
            ResnetBlock(channels=bottleneck_ch, attention=use_middle_attention, **resnet_block_args)
        ])
        ch = bottleneck_ch

        self.up_blocks = nn.ModuleList()
        self.up_samplers = nn.ModuleList()
        self.up_proj_convs = nn.ModuleList()
        self.skip_norm = nn.ModuleList()

        for i in reversed(range(self.num_levels)):
            target_ch = skip_channels.pop()
            self.up_samplers.append(
                ConditionalUpsample(
                    in_channels=ch, out_channels=target_ch, emb_dim=self.emb_dim,
                    scale_factor=2,
                )
            )
            self.skip_norm.append(
                nn.Sequential(
                    RMSNorm2d(num_features=target_ch, eps=1e-6),
                )
            )
            self.up_proj_convs.append(
                nn.Sequential(
                    RMSNorm2d(num_features=target_ch, eps=1e-6),
                    nn.Conv2d(
                        target_ch, target_ch,
                        1,
                    ),
                )
            )

            use_attention = i >= self.start_attn_level

            level_blocks = nn.ModuleList([
                ResnetBlock(channels=target_ch, attention=use_attention, **resnet_block_args)
                for _ in range(num_blocks)
            ])
            self.up_blocks.append(level_blocks)
            ch = target_ch

        self.final_layer = FinalLayer(
            in_channels=ch, out_channels=out_channels,
            emb_dim=self.emb_dim, padding_mode=padding_mode,
        )

        self.apply(lecun_init)

    def forward(self, x: Tensor, time: Tensor, conditions: Optional[Sequence[Tensor]] = None, **keywords) -> Tensor:
        """Return per-site logits for state x at the given flow time and optional conditions."""
        B, C, H, W = x.shape
        min_size = 2 ** self.num_levels
        if H % min_size != 0 or W % min_size != 0:
            raise ValueError(f"Input H/W ({H}/{W}) must be divisible by the total downsampling factor {min_size}")

        if time.ndim != 1 or time.shape[0] != B:
            time = time.flatten().expand(B)
        t_emb = self.time_mlp_embedders(self.time_embedder(time.to(x.device)))

        if self.num_conditions > 0:
            if conditions is None or len(conditions) != self.num_conditions:
                raise ValueError(
                    f"Expected {self.num_conditions} conditions, but got {len(conditions) if conditions else 0}")
            cond_sequence = [t_emb]
            for cond_index, cond_tensor in enumerate(conditions):
                if cond_tensor.ndim != 1 or cond_tensor.shape[0] != B:
                    cond_tensor = cond_tensor.flatten().expand(B)
                c_emb = self.cond_pos_embedders[cond_index](cond_tensor.to(x.device))
                c_emb = self.cond_mlp_embedders[cond_index](c_emb)
                cond_sequence.append(c_emb)
            final_emb = self.mlp_msa(cond_sequence)
        else:
            final_emb = t_emb


        skips, h = [], self.conv_in(x)
        for i in range(self.num_levels):
            for block in self.down_blocks[i]:
                h = block(h, final_emb)
            skips.append(h)
            h = self.down_samplers[i](h, final_emb)

        for block in self.middle_blocks:
            h = block(h, final_emb)

        for i in range(self.num_levels):
            h = self.up_samplers[i](h, final_emb)
            skip_h = self.skip_norm[i](skips.pop())
            h = self.up_proj_convs[i](h * skip_h)
            for block in self.up_blocks[i]:
                h = block(h, final_emb)

        return self.final_layer(h, final_emb)
