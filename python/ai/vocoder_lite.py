"""SV-style lightweight DDSP Continuous-Phase Sinusoidal + Aperiodic iSTFT Vocoder."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from util.wav2mel_numpy import _hann_window, _mel_filterbank


SAMPLE_RATE = 44100
N_FFT = 2048
WIN_LENGTH = 2048
HOP_LENGTH = 512
N_MELS = 128
FMIN = 40.0
FMAX = 16000.0
MAX_HARMONICS = 48


def _mel_center_frequencies(n_mels: int = N_MELS, fmin: float = FMIN, fmax: float = FMAX) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    def hz_to_mel(f):
        return min_log_mel + np.log(f / min_log_hz) / logstep if f >= min_log_hz else f / f_sp

    def mel_to_hz(m):
        m = np.asarray(m, dtype=np.float64)
        f = f_sp * m
        mask = m >= min_log_mel
        f[mask] = min_log_hz * np.exp(logstep * (m[mask] - min_log_mel))
        return f

    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    return mel_to_hz(mel_points[1:-1]).astype(np.float32)


class LiteHarmonicVocoder:
    """Ultra-fast CPU DDSP sinusoidal harmonic + minimum-phase aperiodic noise vocoder.

    Eliminates STFT frame-rate phase modulation buzz and training-pitch valley
    artifacts by extracting the upper vocal-tract formant envelope and driving a
    sample-accurate continuous-phase harmonic oscillator bank plus iSTFT breath/consonant noise.
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        n_fft: int = N_FFT,
        win_length: int = WIN_LENGTH,
        hop_length: int = HOP_LENGTH,
        n_mels: int = N_MELS,
        fmin: float = FMIN,
        fmax: float = FMAX,
        max_harmonics: int = MAX_HARMONICS,
    ):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.n_freqs = n_fft // 2 + 1
        self.max_harmonics = max_harmonics

        self.window = _hann_window(win_length, sym=True).astype(np.float32)
        self.win_rms = float(np.sqrt(np.sum(self.window ** 2)))
        self.mel_basis = _mel_filterbank(sample_rate, n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax).astype(np.float32)
        self.mel_row_sums = np.maximum(self.mel_basis.sum(axis=1), 1e-6).astype(np.float32)
        self.log_mel_row_sums = np.log(self.mel_row_sums)[None, :]

        self.mel_freqs = _mel_center_frequencies(n_mels, fmin, fmax)
        self.fft_freqs = np.linspace(0.0, sample_rate / 2.0, self.n_freqs, dtype=np.float32)

        # Precompute linear interpolation indices [128 -> 1025]
        self.interp_idx = np.clip(
            np.searchsorted(self.mel_freqs, self.fft_freqs) - 1,
            0,
            n_mels - 2,
        )
        f_left = self.mel_freqs[self.interp_idx]
        f_right = self.mel_freqs[self.interp_idx + 1]
        self.interp_alpha = np.clip((self.fft_freqs - f_left) / np.maximum(f_right - f_left, 1e-5), 0.0, 1.0).astype(
            np.float32
        )

        # Smooth bandpass taper outside [fmin, fmax]
        self.freq_taper = np.ones(self.n_freqs, dtype=np.float32)
        low_mask = self.fft_freqs < fmin
        self.freq_taper[low_mask] = np.clip(self.fft_freqs[low_mask] / max(fmin, 1.0), 1e-3, 1.0)
        high_mask = self.fft_freqs > fmax
        self.freq_taper[high_mask] = np.maximum(
            1e-3, np.exp(-((self.fft_freqs[high_mask] - fmax) / 1800.0) ** 2)
        )

        # Soften high harmonics above 2.5kHz into natural breathiness instead of rigid pure sines (eliminates metallic buzz)
        f_norm = np.clip((self.fft_freqs - 2000.0) / 8000.0, 0.0, 1.0)
        self.base_voiced_aperiodicity = (0.002 + 0.55 * (f_norm ** 1.4)).astype(np.float32)

        # Natural Rosenberg/Schroeder glottal phase dispersion constants per harmonic k=1..K
        k_arr = np.arange(1, max_harmonics + 1, dtype=np.float32)
        phase_k = -0.38 * (k_arr ** 1.45)
        self.harm_cos = np.cos(phase_k).astype(np.float32)
        self.harm_sin = np.sin(phase_k).astype(np.float32)

        # Cepstral lifter for smooth vocal-tract formant envelope (preserves F1/F2/F3 sharpness)
        quef = np.arange(self.n_freqs, dtype=np.float32)
        self.lifter = np.exp(-0.5 * ((quef / 75.0) ** 4)).astype(np.float32)

        # Gentle transition from 5-bin local upper envelope (<1.8kHz) to crisp mean envelope (>1.8kHz)
        self.upper_blend = np.clip((np.arange(n_mels, dtype=np.float32) - 38.0) / 22.0, 0.0, 1.0)[None, :]

        # Preserve full 0.8-3.5kHz presence & clarity; gentle natural glottal tilt only above 3.5kHz
        self.voiced_warmth = np.exp(
            -0.5 * (np.maximum(0.0, self.fft_freqs - 3500.0) / 4800.0) ** 1.4
        )[None, :].astype(np.float32)

        # SV-style optional tone controls via environment variables
        self.breathiness = float(os.environ.get("E2S_BREATHINESS", "1.0"))
        self.tension = float(os.environ.get("E2S_TENSION", "0.0"))
        self.noise_gain = float(os.environ.get("E2S_NOISE_GAIN", "1.5"))
        self.voiced_breath = 0.35
        self.unvoiced_level = 0.06

    def _mel_to_linear_grid(self, mel_vals: np.ndarray) -> np.ndarray:
        left = mel_vals[:, self.interp_idx]
        right = mel_vals[:, self.interp_idx + 1]
        return left + (right - left) * self.interp_alpha[None, :]

    def _extract_vocal_tract_filter(self, log_mel: np.ndarray, voiced_col: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Extract smooth causal minimum-phase vocal-tract filter and linear magnitude envelope."""
        log_bin_mel = log_mel - self.log_mel_row_sums
        if abs(self.tension) > 1e-3:
            tilt = np.linspace(-0.4, 0.7, self.n_mels, dtype=np.float32)[None, :] * float(self.tension)
            log_bin_mel = log_bin_mel + tilt

        lin_mel = np.exp(log_bin_mel)

        # Gentle 5-bin local envelope preserves sharp formants (F1/F2/F3) without smearing
        pad_m = np.pad(lin_mel, ((0, 0), (2, 2)), mode="edge")
        local_peak = np.max(np.stack([pad_m[:, i : i + self.n_mels] for i in range(5)], axis=-1), axis=-1)
        k5 = (0.10, 0.20, 0.40, 0.20, 0.10)
        local_mean = sum(pad_m[:, i : i + self.n_mels] * k5[i] for i in range(5))

        smooth_low = (0.60 * local_peak + 0.40 * local_mean) * 1.9
        smooth_high = local_mean * 2.5

        env_mel = (1.0 - self.upper_blend) * smooth_low + self.upper_blend * smooth_high
        freq_shaping = (voiced_col * self.voiced_warmth + (1.0 - voiced_col) * 0.90) * self.freq_taper[None, :]
        log_mag = self._mel_to_linear_grid(np.log(np.maximum(env_mel, 1e-7))) + np.log(
            np.maximum(freq_shaping, 1e-4)
        )

        # Cepstral liftering + causal minimum-phase Hilbert transform
        cep = np.fft.irfft(log_mag, n=self.n_fft, axis=-1).astype(np.float32)
        half_n = self.n_fft // 2
        cep[:, 1:half_n] *= (2.0 * self.lifter[1:half_n])[None, :]
        cep[:, half_n] *= self.lifter[half_n]
        cep[:, half_n + 1 :] = 0.0
        h_vt = np.exp(np.fft.rfft(cep, n=self.n_fft, axis=-1)).astype(np.complex64)
        return h_vt, lin_mel

    def _synthesize_sinusoidal_harmonics(
        self,
        f0: np.ndarray,
        lin_vt: np.ndarray,
        aperiodicity: np.ndarray,
    ) -> np.ndarray:
        """Synthesize continuous-phase sinusoidal harmonics y_harm(n) = sum_k A_k(n) sin(k*phi_0(n) + phi_k)."""
        n_frames = len(f0)
        total_samples = n_frames * self.hop_length
        voiced_idx = np.flatnonzero(f0 > 40.0)
        if len(voiced_idx) == 0:
            return np.zeros(total_samples, dtype=np.float32)

        K = self.max_harmonics
        k_idx = np.arange(1, K + 1, dtype=np.float32)[None, :]
        f_harm = f0[:, None] * k_idx  # [T, K]
        bin_float = f_harm * (float(self.n_fft) / float(self.sample_rate))
        bin_i0 = np.clip(np.floor(bin_float).astype(np.int64), 0, self.n_freqs - 1)
        bin_i1 = np.clip(bin_i0 + 1, 0, self.n_freqs - 1)
        alpha = (bin_float - bin_i0).astype(np.float32)
        t_grid = np.arange(n_frames, dtype=np.int64)[:, None]

        vt_amp = (1.0 - alpha) * lin_vt[t_grid, bin_i0] + alpha * lin_vt[t_grid, bin_i1]
        ap_harm = (1.0 - alpha) * aperiodicity[t_grid, bin_i0] + alpha * aperiodicity[t_grid, bin_i1]
        harm_weight = np.sqrt(np.maximum(0.0, 1.0 - ap_harm ** 2))

        # Preserve harmonic clarity up to 5kHz, smoothly rolling off pure-sine rigidity above 4.5kHz
        nyq_fade = np.exp(-0.5 * (np.maximum(0.0, f_harm - 4500.0) / 3500.0) ** 2).astype(np.float32)
        raw_voiced = (f0 > 40.0).astype(np.float32)
        if n_frames >= 3:
            vp = np.pad(raw_voiced, (1, 1), mode="edge")
            raw_voiced = 0.25 * vp[:-2] + 0.50 * vp[1:-1] + 0.25 * vp[2:]
        voiced_mask = raw_voiced[:, None]
        A_k = (vt_amp * harm_weight * nyq_fade * voiced_mask * (2.0 / 1024.0)).astype(np.float32)

        # Temporal smoothing of harmonic amplitudes (3-frame moving average prevents frame-step clicks)
        if n_frames >= 3:
            A_pad = np.pad(A_k, ((1, 1), (0, 0)), mode="edge")
            A_k = (0.25 * A_pad[:-2] + 0.50 * A_pad[1:-1] + 0.25 * A_pad[2:]).astype(np.float32)

        # Upsample F0 smoothly across voiced regions + tiny organic glottal micro-jitter (removes robotic sine feel)
        frame_centers = np.arange(n_frames, dtype=np.float32) * self.hop_length
        sample_idx = np.arange(total_samples, dtype=np.float32)
        f0_interp = np.interp(
            np.arange(n_frames, dtype=np.float32),
            voiced_idx.astype(np.float32),
            f0[voiced_idx],
        ).astype(np.float32)
        rng = np.random.default_rng()
        if n_frames >= 3:
            jitter = rng.normal(0.0, 0.0018, size=n_frames).astype(np.float32)
            f0_interp = f0_interp * (1.0 + jitter)
        f0_up = np.interp(sample_idx, frame_centers, f0_interp).astype(np.float32)

        phi0 = np.cumsum(2.0 * np.pi * f0_up / float(self.sample_rate), dtype=np.float64).astype(np.float32)
        c1 = np.cos(phi0)
        s1 = np.sin(phi0)
        ck = c1.copy()
        sk = s1.copy()

        f_idx0 = np.clip((sample_idx // self.hop_length).astype(np.int64), 0, n_frames - 1)
        f_idx1 = np.clip(f_idx0 + 1, 0, n_frames - 1)
        f_w = ((sample_idx - f_idx0 * self.hop_length) / float(self.hop_length)).astype(np.float32)

        # Determine active harmonics (skip harmonics whose max amplitude is negligible)
        active_k = int(np.max(np.flatnonzero(np.max(A_k, axis=0) > 1e-6)) + 1) if np.any(A_k > 1e-6) else 0
        y_harm = np.zeros(total_samples, dtype=np.float32)
        for k in range(active_k):
            ak = (1.0 - f_w) * A_k[f_idx0, k] + f_w * A_k[f_idx1, k]
            # Slight organic shimmer on upper harmonics (k >= 6) softens rigid sine-wave sound
            if k >= 5:
                shimmer = 1.0 + 0.04 * np.sin(0.017 * k * phi0 + k * 1.1)
                ak = ak * shimmer
            y_harm += ak * (sk * self.harm_cos[k] + ck * self.harm_sin[k])
            if k + 1 < active_k:
                ck_next = ck * c1 - sk * s1
                sk = sk * c1 + ck * s1
                ck = ck_next
        return y_harm

    def _stft_frames(self, signal: np.ndarray, n_frames: int) -> np.ndarray:
        shape = (n_frames, self.win_length)
        strides = (signal.strides[0] * self.hop_length, signal.strides[0])
        frames = np.lib.stride_tricks.as_strided(signal, shape=shape, strides=strides)
        windowed = frames * self.window[None, :]
        return np.fft.rfft(windowed, n=self.n_fft, axis=-1).astype(np.complex64)

    def _istft_ola(self, spec: np.ndarray, total_samples: int, pad_left: int) -> np.ndarray:
        time_frames = np.fft.irfft(spec, n=self.n_fft, axis=-1).astype(np.float32)
        time_frames *= self.window[None, :]

        n_frames = len(spec)
        padded_len = (n_frames - 1) * self.hop_length + self.win_length
        out = np.zeros(padded_len, dtype=np.float32)
        norm = np.zeros(padded_len, dtype=np.float32)
        win_sq = (self.window ** 2).astype(np.float32)

        overlap = self.win_length // self.hop_length
        for phase in range(overlap):
            sub_frames = time_frames[phase::overlap]
            n_sub = len(sub_frames)
            if n_sub == 0:
                continue
            start = phase * self.hop_length
            end = start + n_sub * self.win_length
            out[start:end] += sub_frames.reshape(-1)
            norm[start:end] += np.tile(win_sq, n_sub)

        out = out / np.maximum(norm, 1e-6)
        return out[pad_left : pad_left + total_samples].astype(np.float32)

    def synthesize(self, log_mel: np.ndarray, f0: np.ndarray) -> np.ndarray:
        """Synthesize 44.1kHz waveform from log_mel [T, 128] and f0 [T] in Hz."""
        if log_mel.ndim == 3:
            log_mel = log_mel[0]
        if f0.ndim == 2:
            f0 = f0[0]
        log_mel = np.asarray(log_mel, dtype=np.float32)
        f0 = np.asarray(f0, dtype=np.float32)
        n_frames = len(log_mel)
        if n_frames == 0:
            return np.zeros(0, dtype=np.float32)

        total_samples = n_frames * self.hop_length
        pad_left = (self.win_length - self.hop_length) // 2
        voiced_col = (f0 > 40.0).astype(np.float32)[:, None]

        # 1. Extract smooth minimum-phase vocal tract response & linear envelope
        h_vt, lin_mel = self._extract_vocal_tract_filter(log_mel, voiced_col)
        lin_vt = np.abs(h_vt).astype(np.float32)

        # 2. Adaptive aperiodicity (voiced breathiness vs unvoiced consonant noise)
        low_e = np.mean(log_mel[:, :45], axis=1, keepdims=True)
        high_e = np.mean(log_mel[:, 80:], axis=1, keepdims=True)
        hf_boost = np.clip((high_e - low_e + 1.5) / 4.0, 0.0, 1.0)
        voiced_ap = np.clip(
            (self.base_voiced_aperiodicity[None, :] + 0.18 * hf_boost * (self.fft_freqs[None, :] > 3200.0))
            * self.voiced_breath
            * self.breathiness,
            0.0,
            0.85,
        )
        # Unvoiced consonant noise level relative to voiced harmonics (keeps sibilants from piercing)
        aperiodicity = (voiced_col * voiced_ap + (1.0 - voiced_col) * self.unvoiced_level).astype(np.float32)

        # 3. Synthesize pure continuous-phase sinusoidal harmonics in time domain (zero STFT frame buzz!)
        y_harm = self._synthesize_sinusoidal_harmonics(f0, lin_vt, aperiodicity)

        # 4. Synthesize minimum-phase filtered aperiodic noise (consonants + breathiness) via fast iSTFT
        rng = np.random.default_rng()
        e_noise_time = rng.standard_normal(total_samples + pad_left * 2, dtype=np.float32)
        e_noise_spec = self._stft_frames(e_noise_time, n_frames) / max(self.win_rms, 1e-6)
        y_noise = self._istft_ola(h_vt * aperiodicity * e_noise_spec, total_samples, pad_left) * self.noise_gain

        wav = (y_harm + y_noise).astype(np.float32)

        # 5. Smooth frame-level broadband envelope alignment & soft-knee peak tamer
        rms = float(np.sqrt(np.mean(wav ** 2))) + 1e-6
        threshold = 3.0 * rms
        above = np.abs(wav) > threshold
        if np.any(above):
            sign = np.sign(wav[above])
            excess = (np.abs(wav[above]) - threshold) / threshold
            wav[above] = sign * threshold * (1.0 + np.tanh(excess))
        return wav.astype(np.float32)

    def run(self, output_names, input_feed: dict) -> list[np.ndarray]:
        """Drop-in ONNXRuntime-compatible interface: vocoder.run(['waveform'], {'mel': ..., 'f0': ...})."""
        wav = self.synthesize(input_feed["mel"], input_feed["f0"])
        return [wav[None, :]]
