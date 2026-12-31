"""Shared 1D WaveNet-style Conditional Flow Matching (OT-CFM) denoiser."""

from __future__ import annotations

import math

try:
    from .runtime_utils import sample_ot_cfm_numpy
except ImportError:
    from runtime_utils import sample_ot_cfm_numpy
import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    """Map scalar flow time t in [0, 1] to a dense embedding vector."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B] in [0, 1]
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=t.dtype)
            / max(1, half - 1)
        )
        angles = (t[:, None] * 1000.0) * freqs[None, :]
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return self.mlp(emb)


class WaveNetBlock(nn.Module):
    """Gated dilated 1D residual block conditioned on frame features and time."""

    def __init__(
        self,
        residual_channels: int,
        cond_channels: int,
        dilation: int,
        separable: bool = False,
    ):
        super().__init__()
        self.separable = separable
        self.time_proj = nn.Linear(residual_channels, residual_channels)
        if separable:
            # 5-tap depthwise dilated conv + 1x1 pointwise expansion (~80% fewer MACs)
            self.dilated_conv = nn.Sequential(
                nn.Conv1d(
                    residual_channels,
                    residual_channels,
                    kernel_size=5,
                    padding=2 * dilation,
                    dilation=dilation,
                    groups=residual_channels,
                ),
                nn.Conv1d(residual_channels, residual_channels * 2, kernel_size=1),
            )
        else:
            self.dilated_conv = nn.Conv1d(
                residual_channels,
                residual_channels * 2,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
            )
        self.cond_proj = nn.Conv1d(cond_channels, residual_channels * 2, kernel_size=1)
        self.out_proj = nn.Conv1d(residual_channels, residual_channels * 2, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        t_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, C, T], cond: [B, Cc, T], t_emb: [B, C]
        h = x + self.time_proj(t_emb).unsqueeze(-1)
        h = self.dilated_conv(h) + self.cond_proj(cond)
        gate_a, gate_b = h.chunk(2, dim=1)
        h = torch.tanh(gate_a) * torch.sigmoid(gate_b)
        res, skip = self.out_proj(h).chunk(2, dim=1)
        return (x + res) * (2.0 ** -0.5), skip


class WaveNetDenoiser(nn.Module):
    """Predict OT-CFM velocity v(x_t, t, cond) for 1D acoustic/F0 sequences."""

    def __init__(
        self,
        in_channels: int,
        cond_channels: int,
        residual_channels: int = 192,
        num_layers: int = 12,
        dilation_cycle: int = 4,
        separable: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.cond_channels = cond_channels
        self.residual_channels = residual_channels
        self.num_layers = num_layers
        self.dilation_cycle = dilation_cycle
        self.separable = separable

        self.in_proj = nn.Conv1d(in_channels, residual_channels, kernel_size=1)
        self.time_embed = SinusoidalTimeEmbedding(residual_channels)
        self.blocks = nn.ModuleList(
            [
                WaveNetBlock(
                    residual_channels=residual_channels,
                    cond_channels=cond_channels,
                    dilation=2 ** (layer_idx % dilation_cycle),
                    separable=separable,
                )
                for layer_idx in range(num_layers)
            ]
        )
        self.out_proj = nn.Sequential(
            nn.SiLU(),
            nn.Conv1d(residual_channels, residual_channels, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(residual_channels, in_channels, kernel_size=1),
        )

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x_t: [B, T, D] noisy sample at time t
            t: [B] flow time in [0, 1]
            cond: [B, T, C] frame-level condition sequence
        Returns:
            predicted velocity [B, T, D]
        """
        h = self.in_proj(x_t.transpose(1, 2))
        c = cond.transpose(1, 2)
        t_emb = self.time_embed(t)

        skip_sum = None
        for block in self.blocks:
            h, skip = block(h, c, t_emb)
            skip_sum = skip if skip_sum is None else skip_sum + skip

        out = skip_sum * (len(self.blocks) ** -0.5)
        return self.out_proj(out).transpose(1, 2)


def sample_ot_cfm(
    denoiser: WaveNetDenoiser,
    cond: torch.Tensor,
    out_channels: int,
    steps: int = 4,
    temperature: float = 0.45,
    seed: int | None = None,
    init_x: torch.Tensor | None = None,
    t_start: float = 0.6,
    noise_smooth_kernel: int = 5,
    method: str = "euler",
) -> torch.Tensor:
    """Integrate the learned OT-CFM velocity field from t=t_start to t=1.

    Supports fast ``euler`` (1 NFE/step) and ``midpoint`` / ``rk2`` (2 NFE/step).
    When ``init_x`` and ``t_start > 0`` are provided, performs shallow flow matching.
    """
    batch_size, seq_len, _ = cond.shape
    device = cond.device
    dtype = cond.dtype

    generator = None
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))

    if temperature > 0.0:
        eps = torch.randn(
            (batch_size, seq_len, out_channels),
            device=device,
            dtype=dtype,
            generator=generator,
        )
        if noise_smooth_kernel > 1 and seq_len >= noise_smooth_kernel:
            pad = noise_smooth_kernel // 2
            eps = torch.nn.functional.avg_pool1d(
                eps.transpose(1, 2),
                kernel_size=noise_smooth_kernel,
                stride=1,
                padding=pad,
            ).transpose(1, 2)
            eps = eps * (noise_smooth_kernel ** 0.5)
        eps = eps * float(temperature)
    else:
        eps = torch.zeros((batch_size, seq_len, out_channels), device=device, dtype=dtype)

    t0_base = float(max(0.0, min(0.95, t_start)))
    if init_x is not None and t0_base > 0.0:
        x = t0_base * init_x + (1.0 - t0_base) * eps
    else:
        t0_base = 0.0
        x = eps

    steps = max(1, int(steps))
    dt = (1.0 - t0_base) / steps
    use_midpoint = str(method).lower() in {"midpoint", "rk2"}
    for step_idx in range(steps):
        t0 = torch.full((batch_size,), t0_base + step_idx * dt, device=device, dtype=dtype)
        v1 = denoiser(x, t0, cond)
        if use_midpoint:
            x_mid = x + 0.5 * dt * v1
            t_mid = torch.full((batch_size,), t0_base + (step_idx + 0.5) * dt, device=device, dtype=dtype)
            v2 = denoiser(x_mid, t_mid, cond)
            x = x + dt * v2
        else:
            x = x + dt * v1
    return x
