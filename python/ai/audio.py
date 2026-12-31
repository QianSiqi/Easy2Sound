"""Audio feature extraction and mel inversion shared by training and inference."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from util.wav2mel_numpy import PitchAdjustableMelSpectrogramNumpy


SAMPLE_RATE = 44100
N_FFT = 2048
HOP_LENGTH = 512
WIN_LENGTH = 2048
N_MELS = 128
FMIN = 40.0
FMAX = 16000.0

_MEL_EXTRACTOR = PitchAdjustableMelSpectrogramNumpy(
    sample_rate=SAMPLE_RATE,
    n_fft=N_FFT,
    win_length=WIN_LENGTH,
    hop_length=HOP_LENGTH,
    f_min=FMIN,
    f_max=FMAX,
    n_mels=N_MELS,
    center=False,
)


def load_audio(path: str | Path, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    from math import gcd
    from scipy.signal import resample_poly
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != sample_rate:
        g = gcd(sr, sample_rate)
        wav = resample_poly(wav, sample_rate // g, sr // g).astype(np.float32)
    return wav.astype(np.float32)


def extract_log_mel(wav: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Extract log-mel frames without running the slower F0 estimator."""
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz audio, got {sample_rate} Hz")

    mel = _MEL_EXTRACTOR(wav)
    return _MEL_EXTRACTOR.dynamic_range_compression(mel).T.astype(np.float32)


def extract_features(wav: np.ndarray, sample_rate: int = SAMPLE_RATE) -> tuple[np.ndarray, np.ndarray]:
    """Extract log-F0+UV features and log-mel target frames."""
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz audio, got {sample_rate} Hz")

    log_mel = extract_log_mel(wav, sample_rate)
    n_frames = len(log_mel)

    try:
        import parselmouth
        snd = parselmouth.Sound(wav.astype(np.float64), sampling_frequency=float(sample_rate))
        time_step = HOP_LENGTH / float(sample_rate)
        pitch = snd.to_pitch_ac(
            time_step=time_step,
            pitch_floor=65.4,    # C2
            pitch_ceiling=2093.0, # C7
        )
        # 与 center=False 的 mel 帧中心对齐
        frame_times = (np.arange(n_frames, dtype=np.float64) * HOP_LENGTH + WIN_LENGTH * 0.5) / float(sample_rate)
        f0 = np.array([pitch.get_value_at_time(float(t)) for t in frame_times], dtype=np.float32)
        f0 = np.nan_to_num(f0, nan=0.0)
        voiced = (f0 > 0.0).astype(np.float32)
    except ImportError:
        import librosa
        f0, voiced, _ = librosa.pyin(
            wav,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=sample_rate,
            frame_length=N_FFT,
            hop_length=HOP_LENGTH,
            center=False,
            fill_na=0.0,
        )
        if f0 is None:
            f0 = np.zeros(n_frames, dtype=np.float32)
            voiced = np.zeros(n_frames, dtype=bool)
        f0 = np.nan_to_num(f0, nan=0.0).astype(np.float32)
        voiced = np.asarray(voiced, dtype=np.float32)
        n_frames = min(n_frames, len(f0), len(voiced))
        log_mel = log_mel[:n_frames]
        f0 = f0[:n_frames]
        voiced = voiced[:n_frames]

    log_f0 = np.zeros(n_frames, dtype=np.float32)
    valid = f0 > 0
    log_f0[valid] = np.log(f0[valid])

    features = np.stack([log_f0, voiced], axis=-1).astype(np.float32)
    return features, log_mel


def build_pitch_features(
    midi: np.ndarray,
    voiced: np.ndarray | None = None,
) -> np.ndarray:
    """Make model inputs from MIDI pitch values plus UV flags."""
    midi = np.asarray(midi, dtype=np.float32)
    if voiced is None:
        voiced = midi > 0
    voiced = np.asarray(voiced, dtype=np.float32)

    hz = 440.0 * np.power(2.0, (midi - 69.0) / 12.0)
    log_f0 = np.zeros_like(hz, dtype=np.float32)
    valid = voiced > 0
    log_f0[valid] = np.log(np.maximum(hz[valid], 1e-5))
    return np.stack([log_f0, voiced], axis=-1).astype(np.float32)


def invert_log_mel(log_mel: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Convert log-mel [frames, mels] to waveform using Griffin-Lim."""
    import librosa
    mel = np.exp(np.asarray(log_mel, dtype=np.float32).T)
    wav = librosa.feature.inverse.mel_to_audio(
        mel,
        sr=sample_rate,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        fmin=FMIN,
        fmax=FMAX,
        power=2.0,
        n_iter=32,
    )
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    if peak > 0:
        wav = wav / max(peak, 0.97)
    return wav.astype(np.float32)


def save_wav(path: str | Path, wav: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav, sample_rate)

