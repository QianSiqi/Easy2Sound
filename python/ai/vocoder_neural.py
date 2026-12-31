"""SV-style lightweight Neural Source-Filter iSTFTNet Vocoder (short-window hop=16, n_fft=64)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


SAMPLE_RATE = 44100
N_MELS = 128
HOP_LENGTH = 512

# Short-window iSTFT head: 8 * 4 = 32x conv upsample, then hop=16 iSTFT -> 32 * 16 = 512
ISTFT_N_FFT = 64
ISTFT_HOP = 16
ISTFT_WIN = 64
MAX_HARMONICS = 12


class SepResBlock(nn.Module):
    """Lightweight depthwise-separable dilated residual block (1/10th MACs of HiFiGAN MRF)."""

    def __init__(self, channels: int, kernel_size: int = 7, dilations: tuple[int, ...] = (1, 3, 5)):
        super().__init__()
        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()
        for d in dilations:
            pad = (kernel_size - 1) * d // 2
            self.convs1.append(
                nn.Sequential(
                    nn.LeakyReLU(0.1),
                    nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=d, groups=channels),
                    nn.Conv1d(channels, channels, 1),
                )
            )
            self.convs2.append(
                nn.Sequential(
                    nn.LeakyReLU(0.1),
                    nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2, groups=channels),
                    nn.Conv1d(channels, channels, 1),
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            xt = c1(x)
            xt = c2(xt)
            x = x + xt
        return x


def build_nsf_sine_source_torch(
    f0: torch.Tensor,
    voiced: torch.Tensor,
    hop_length: int = HOP_LENGTH,
    sample_rate: int = SAMPLE_RATE,
    num_harmonics: int = 24,
) -> torch.Tensor:
    """Continuous-phase multi-harmonic sine + noise source at 44.1kHz (covers up to 10kHz+)."""
    batch_size, n_frames = f0.shape
    total_samples = n_frames * hop_length
    device = f0.device

    f0_up = F.interpolate(f0.unsqueeze(1), size=total_samples, mode="linear", align_corners=False).squeeze(1)
    v_up = F.interpolate(voiced.unsqueeze(1), size=total_samples, mode="linear", align_corners=False).squeeze(1)

    phase = torch.cumsum(2.0 * np.pi * f0_up / float(sample_rate), dim=-1)
    k_idx = torch.arange(1, num_harmonics + 1, device=device, dtype=torch.float32).view(1, num_harmonics, 1)
    harm_freqs = f0_up.unsqueeze(1) * k_idx
    aa_mask = torch.clamp((14000.0 - harm_freqs) / 1500.0, 0.0, 1.0)
    # 24 harmonics with gentle 1/k^0.65 roll-off so 2.5k-8kHz harmonics stay sharp and crisp
    sines = (torch.sin(phase.unsqueeze(1) * k_idx) / (k_idx ** 0.65)) * aa_mask
    sine_sum = sines.sum(dim=1) * (0.12 * v_up)
    noise = torch.randn_like(sine_sum) * (0.002 * v_up + 0.02 * (1.0 - v_up))
    return (sine_sum + noise).unsqueeze(1)  # [B, 1, N]


class LiteNSFiSTFTGenerator(nn.Module):
    """Exportable ONNX generator: (mel [B, 128, T], f0_source [B, 1, T*512]) -> (spec_mag, spec_cos, spec_sin)."""

    def __init__(self, initial_channel: int = 192, n_fft: int = ISTFT_N_FFT):
        super().__init__()
        self.n_fft = n_fft
        self.n_bins = n_fft // 2 + 1  # 33

        self.conv_pre = nn.Conv1d(N_MELS, initial_channel, kernel_size=7, padding=3)

        # Stage 1: 8x upsample (86 Hz -> 689 Hz)
        c1 = initial_channel // 2  # 96
        self.up1 = nn.ConvTranspose1d(initial_channel, c1, kernel_size=16, stride=8, padding=4)
        self.source_down1 = nn.Conv1d(1, c1, kernel_size=128, stride=64, padding=32)
        self.res1 = nn.ModuleList([SepResBlock(c1, 5, (1, 3, 5)), SepResBlock(c1, 7, (1, 3, 5))])

        # Stage 2: 4x upsample (689 Hz -> 2756 Hz, matching hop=16 iSTFT!)
        c2 = c1 // 2  # 48
        self.up2 = nn.ConvTranspose1d(c1, c2, kernel_size=8, stride=4, padding=2)
        self.source_down2 = nn.Conv1d(1, c2, kernel_size=32, stride=16, padding=8)
        self.res2 = nn.ModuleList([SepResBlock(c2, 5, (1, 3, 5)), SepResBlock(c2, 7, (1, 3, 5))])

        # Predict 1.45ms short-window STFT real & imag (or mag & cos/sin) directly
        self.conv_post = nn.Sequential(
            nn.LeakyReLU(0.1),
            nn.Conv1d(c2, self.n_bins * 3, kernel_size=7, padding=3),
        )

    def forward(self, mel: torch.Tensor, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # mel: [B, 128, T], source: [B, 1, T*512]
        x = self.conv_pre(mel)

        x = F.leaky_relu(x, 0.1)
        x = self.up1(x) + self.source_down1(source)
        xs = self.res1[0](x) + self.res1[1](x)
        x = xs * 0.5

        x = F.leaky_relu(x, 0.1)
        x = self.up2(x) + self.source_down2(source)
        xs = self.res2[0](x) + self.res2[1](x)
        x = xs * 0.5

        out = self.conv_post(x)  # [B, 99, T*32]
        log_mag, phase_real, phase_imag = torch.split(out, self.n_bins, dim=1)
        mag = torch.exp(torch.clamp(log_mag, min=-10.0, max=4.5))
        norm = torch.sqrt(phase_real ** 2 + phase_imag ** 2 + 1e-8)
        cos_p = phase_real / norm
        sin_p = phase_imag / norm
        return mag, cos_p, sin_p


class LiteNSFiSTFTNet(nn.Module):
    """End-to-end trainable NSF-iSTFTNet (short 1.45ms window eliminates 86Hz metallic buzz)."""

    def __init__(self, initial_channel: int = 192):
        super().__init__()
        self.generator = LiteNSFiSTFTGenerator(initial_channel=initial_channel, n_fft=ISTFT_N_FFT)
        self.register_buffer("window", torch.hann_window(ISTFT_WIN))

    def forward(self, log_mel: torch.Tensor, f0: torch.Tensor, voiced: torch.Tensor) -> torch.Tensor:
        # log_mel: [B, T, 128], f0: [B, T], voiced: [B, T]
        source = build_nsf_sine_source_torch(f0, voiced)
        mag, cos_p, sin_p = self.generator(log_mel.transpose(1, 2), source)
        # Pad 1 frame at the end for center=True torch.istft alignment (T*32 + 1 frames -> T*512 samples)
        mag = F.pad(mag, (0, 1), mode="replicate")
        cos_p = F.pad(cos_p, (0, 1), mode="replicate")
        sin_p = F.pad(sin_p, (0, 1), mode="replicate")
        spec = torch.complex(mag * cos_p, mag * sin_p)
        return torch.istft(
            spec,
            n_fft=ISTFT_N_FFT,
            hop_length=ISTFT_HOP,
            win_length=ISTFT_WIN,
            window=self.window,
            length=log_mel.shape[1] * HOP_LENGTH,
        )


class OnnxNSFiSTFTVocoder:
    """PyTorch-free ONNX + NumPy NSF-iSTFTNet vocoder for fast, natural CPU synthesis."""

    def __init__(self, onnx_path: str | Path):
        import onnxruntime as ort
        from util.wav2mel_numpy import _hann_window

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.window = _hann_window(ISTFT_WIN, sym=True).astype(np.float32)

    def _build_source_numpy(self, f0: np.ndarray, voiced: np.ndarray) -> np.ndarray:
        n_frames = len(f0)
        total_samples = n_frames * HOP_LENGTH
        frame_centers = np.linspace(0, total_samples - 1, n_frames, dtype=np.float32)
        sample_idx = np.arange(total_samples, dtype=np.float32)
        f0_up = np.interp(sample_idx, frame_centers, f0).astype(np.float32)
        v_up = np.interp(sample_idx, frame_centers, voiced).astype(np.float32)

        phase = np.cumsum(2.0 * np.pi * f0_up / float(SAMPLE_RATE), dtype=np.float64).astype(np.float32)
        c1 = np.cos(phase)
        s1 = np.sin(phase)
        ck = c1.copy()
        sk = s1.copy()
        sine_sum = sk.copy()
        for k in range(2, 25):
            ck_next = ck * c1 - sk * s1
            sk = sk * c1 + ck * s1
            ck = ck_next
            aa = np.clip((14000.0 - f0_up * float(k)) / 1500.0, 0.0, 1.0).astype(np.float32)
            sine_sum += (sk / (float(k) ** 0.65)) * aa

        rng = np.random.default_rng()
        noise = rng.standard_normal(total_samples).astype(np.float32) * (0.002 * v_up + 0.02 * (1.0 - v_up))
        return (sine_sum * (0.12 * v_up) + noise).astype(np.float32)[None, None, :]

    def _istft_center(self, spec: np.ndarray, total_samples: int) -> np.ndarray:
        # spec: [T_istft, 33] complex64
        time_frames = np.fft.irfft(spec, n=ISTFT_N_FFT, axis=-1).astype(np.float32)
        time_frames *= self.window[None, :]

        n_frames = len(spec)
        padded_len = (n_frames - 1) * ISTFT_HOP + ISTFT_WIN
        out = np.zeros(padded_len, dtype=np.float32)
        norm = np.zeros(padded_len, dtype=np.float32)
        win_sq = (self.window ** 2).astype(np.float32)

        overlap = ISTFT_WIN // ISTFT_HOP  # 4
        for phase in range(overlap):
            sub_frames = time_frames[phase::overlap]
            n_sub = len(sub_frames)
            if n_sub == 0:
                continue
            start = phase * ISTFT_HOP
            end = start + n_sub * ISTFT_WIN
            out[start:end] += sub_frames.reshape(-1)
            norm[start:end] += np.tile(win_sq, n_sub)

        pad = ISTFT_N_FFT // 2
        out = out / np.maximum(norm, 1e-6)
        return out[pad : pad + total_samples].astype(np.float32)

    def synthesize(self, log_mel: np.ndarray, f0: np.ndarray) -> np.ndarray:
        if log_mel.ndim == 3:
            log_mel = log_mel[0]
        if f0.ndim == 2:
            f0 = f0[0]
        log_mel = np.asarray(log_mel, dtype=np.float32)
        f0 = np.asarray(f0, dtype=np.float32)
        n_frames = len(log_mel)
        if n_frames == 0:
            return np.zeros(0, dtype=np.float32)

        voiced = (f0 > 40.0).astype(np.float32)
        source = self._build_source_numpy(f0, voiced)
        mag, cos_p, sin_p = self.session.run(
            ["mag", "cos_p", "sin_p"],
            {"mel": log_mel.T[None, :, :], "source": source},
        )
        # mag/cos_p/sin_p: [1, 33, T*32] -> [T*32, 33] + replicate last frame
        mag = np.concatenate([mag[0].T, mag[0].T[-1:]], axis=0)
        cos_p = np.concatenate([cos_p[0].T, cos_p[0].T[-1:]], axis=0)
        sin_p = np.concatenate([sin_p[0].T, sin_p[0].T[-1:]], axis=0)
        spec = (mag * (cos_p + 1j * sin_p)).astype(np.complex64)
        return self._istft_center(spec, n_frames * HOP_LENGTH)

    def run(self, output_names, input_feed: dict) -> list[np.ndarray]:
        wav = self.synthesize(input_feed["mel"], input_feed["f0"])
        return [wav[None, :]]
