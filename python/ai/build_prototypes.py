#!/usr/bin/env python3
"""Build time-normalized phone mel prototypes from aligned TextGrid/WAV pairs."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from .audio import HOP_LENGTH, SAMPLE_RATE, extract_log_mel, load_audio
    from .textgrid import read_interval_tier
    from .phones import phone_class
except ImportError:
    from audio import HOP_LENGTH, SAMPLE_RATE, extract_log_mel, load_audio
    from textgrid import read_interval_tier
    from phones import phone_class


def resize_frames(frames: np.ndarray, size: int) -> np.ndarray:
    if len(frames) == size:
        return frames.astype(np.float32)
    if len(frames) == 1:
        return np.repeat(frames.astype(np.float32), size, axis=0)
    source = np.arange(len(frames), dtype=np.float32)
    target = np.linspace(0.0, len(frames) - 1, size, dtype=np.float32)
    return np.stack(
        [np.interp(target, source, frames[:, band]) for band in range(frames.shape[1])],
        axis=-1,
    ).astype(np.float32)


def build_prototypes(singer_dir: Path, textgrid_dir: Path, output: Path, frames: int = 16) -> None:
    collected = defaultdict(list)
    frame_seconds = HOP_LENGTH / SAMPLE_RATE

    for wav_path in sorted(singer_dir.glob("*.wav")):
        grid_path = textgrid_dir / f"{wav_path.stem}.TextGrid"
        if not grid_path.exists():
            continue
        mel = extract_log_mel(load_audio(wav_path))
        for start, end, phone in read_interval_tier(grid_path):
            limit = 2.0 if phone_class(phone) in ("vowel", "syllabic_nasal") else 0.4
            if not phone or end <= start or end - start > limit:
                continue
            first = max(0, int(np.floor(start / frame_seconds)))
            if first >= len(mel):
                continue
            last = min(len(mel), max(first + 1, int(np.ceil(end / frame_seconds))))
            segment = mel[first:last]
            if len(segment) == 0:
                continue
            collected[phone].append(resize_frames(segment, frames))

    prototypes = {
        phone: np.median(np.stack(samples, axis=0), axis=0).astype(np.float32)
        for phone, samples in collected.items()
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **prototypes)
    print(f"[prototype] phones={len(prototypes)} output={output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--singer", required=True)
    parser.add_argument("--textgrid-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--frames", type=int, default=16)
    args = parser.parse_args()
    build_prototypes(
        Path(args.singer).resolve(),
        Path(args.textgrid_dir).resolve(),
        Path(args.output).resolve(),
        args.frames,
    )


if __name__ == "__main__":
    main()
