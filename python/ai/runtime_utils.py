"""PyTorch-free NumPy runtime utilities for F0 post-processing and OT-CFM sampling."""

from __future__ import annotations

import numpy as np


def apply_f0_deviation(
    midi_curve: np.ndarray,
    predicted_log_deviation: np.ndarray,
    voiced: np.ndarray,
    strength: float = 0.35,
    max_cents: float = 35.0,
) -> np.ndarray:
    """Apply a bounded, smoothed log-F0 residual to a MIDI melody."""
    base = np.asarray(midi_curve, dtype=np.float32)
    residual = np.asarray(predicted_log_deviation, dtype=np.float32)
    active = np.asarray(voiced, dtype=np.float32) > 0.5
    if base.shape != residual.shape or base.shape != active.shape:
        raise ValueError("MIDI, F0 deviation, and voiced arrays must have matching shapes")

    cents = np.nan_to_num(residual, nan=0.0, posinf=0.0, neginf=0.0)
    cents = cents * (1200.0 / np.log(2.0)) * float(strength)
    cents = np.clip(cents, -abs(max_cents), abs(max_cents))

    kernel = np.asarray([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float32) / 9.0
    starts = np.flatnonzero(active & np.concatenate(([True], ~active[:-1])))
    ends = np.flatnonzero(active & np.concatenate((~active[1:], [True]))) + 1
    result = base.copy()
    for start, end in zip(starts, ends):
        run = cents[start:end]
        padded = np.pad(run, (2, 2), mode="edge")
        result[start:end] += np.convolve(padded, kernel, mode="valid") / 100.0
    return result


def sample_ot_cfm_numpy(
    denoiser_fn,
    cond: np.ndarray,
    out_channels: int,
    steps: int = 4,
    temperature: float = 0.45,
    seed: int | None = None,
    init_x: np.ndarray | None = None,
    t_start: float = 0.6,
    noise_smooth_kernel: int = 5,
    method: str = "euler",
) -> np.ndarray:
    """Pure NumPy OT-CFM sampler for PyTorch-free ONNX Runtime inference."""
    batch_size, seq_len, _ = cond.shape
    if temperature > 0.0:
        rng = np.random.default_rng(int(seed)) if seed is not None else np.random.default_rng()
        eps = rng.standard_normal((batch_size, seq_len, out_channels), dtype=np.float32)
        if noise_smooth_kernel > 1 and seq_len >= noise_smooth_kernel:
            pad = noise_smooth_kernel // 2
            padded = np.pad(eps, ((0, 0), (pad, pad), (0, 0)), mode="constant")
            cumsum = np.cumsum(padded, axis=1)
            zeros = np.zeros((batch_size, 1, out_channels), dtype=np.float32)
            cumsum = np.concatenate([zeros, cumsum], axis=1)
            eps = (cumsum[:, noise_smooth_kernel:, :] - cumsum[:, :-noise_smooth_kernel, :]) * (
                noise_smooth_kernel ** 0.5 / float(noise_smooth_kernel)
            )
        eps = (eps * float(temperature)).astype(np.float32)
    else:
        eps = np.zeros((batch_size, seq_len, out_channels), dtype=np.float32)

    t0_base = float(max(0.0, min(0.95, t_start)))
    if init_x is not None and t0_base > 0.0:
        x = (t0_base * init_x + (1.0 - t0_base) * eps).astype(np.float32)
    else:
        t0_base = 0.0
        x = eps

    steps = max(1, int(steps))
    dt = np.float32((1.0 - t0_base) / steps)
    use_midpoint = str(method).lower() in {"midpoint", "rk2"}
    for step_idx in range(steps):
        t0 = np.full((batch_size,), t0_base + step_idx * float(dt), dtype=np.float32)
        v1 = denoiser_fn(x, t0, cond)
        if use_midpoint:
            x_mid = x + np.float32(0.5) * dt * v1
            t_mid = np.full((batch_size,), t0_base + (step_idx + 0.5) * float(dt), dtype=np.float32)
            v2 = denoiser_fn(x_mid, t_mid, cond)
            x = x + dt * v2
        else:
            x = x + dt * v1
    return x.astype(np.float32)
