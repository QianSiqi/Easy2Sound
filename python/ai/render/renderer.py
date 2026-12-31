#!/usr/bin/env python3
"""Minimal AI renderer for TTS+F0 experiments.

This file is dependency-light for quick MVP testing. It supports:
- existing e2s pitch controls (`pt_x`/`pt_y` and `pitch_string`) to shape F0
- deterministic formant-like synthesis that returns float waveform data
- optional NumPy acceleration when installed, with pure Python fallback
"""

from __future__ import annotations

import math
import random

try:
    import numpy as np
except Exception:
    np = None





def _to_uint6(c: int) -> int:
    if c >= 97:
        return c - 71
    if c >= 65:
        return c - 65
    if c >= 48:
        return c + 4
    if c == 43:
        return 62
    if c == 47:
        return 63
    raise ValueError(f"Invalid Base64 char: {chr(c)}")


def _to_int12(two_chars: str) -> int:
    uint12 = _to_uint6(ord(two_chars[0])) << 6 | _to_uint6(ord(two_chars[1]))
    if uint12 >> 11 & 1:
        return uint12 - 4096
    return uint12


def _decode_pitch_string(pitch_string: str):
    """Decode AA / AA#N# encoded cents curve.

    Returns a list[float] or `None`.
    """
    if not pitch_string:
        return None

    out: list[float] = []
    i = 0
    while i < len(pitch_string):
        if i + 1 >= len(pitch_string):
            break

        chunk = pitch_string[i : i + 2]
        try:
            v = float(_to_int12(chunk))
        except Exception:
            break
        i += 2

        rep = 1
        if i < len(pitch_string) and pitch_string[i] == '#':
            close = pitch_string.find('#', i + 1)
            if close != -1:
                try:
                    rep = int(pitch_string[i + 1 : close]) + 1
                except ValueError:
                    rep = 1
                i = close + 1

        out.extend([v] * max(1, rep))

    return out if out else None


def _interp_points(xs, ys):
    if not xs:
        return None
    if len(xs) == 1:
        return [float(ys[0]) if ys else 0.0]

    xs = [float(v) for v in xs]
    ys = [float(v) for v in ys]
    last_x = xs[-1]
    seg_len = max(2, int(last_x) if last_x > 0 else 2)

    xp = [i * last_x / (seg_len - 1) for i in range(seg_len)]
    ys_out: list[float] = []

    for t in xp:
        if t <= xs[0]:
            ys_out.append(ys[0])
            continue
        if t >= xs[-1]:
            ys_out.append(ys[-1])
            continue

        for j in range(len(xs) - 1):
            if xs[j] <= t <= xs[j + 1]:
                dx = xs[j + 1] - xs[j]
                if dx > 0:
                    r = (t - xs[j]) / dx
                    ys_out.append(ys[j] + r * (ys[j + 1] - ys[j]))
                else:
                    ys_out.append(ys[j])
                break

    return ys_out


def _resample_cents(curve, n):
    if curve is None or len(curve) == 0:
        return [0.0] * n
    if len(curve) == 1:
        return [float(curve[0])] * n
    if n <= 1:
        return [float(curve[0])]

    if np is not None:
        c = np.asarray(curve, dtype=np.float32)
        x = np.linspace(0, len(c) - 1, n)
        return np.interp(x, np.arange(len(c)), c).astype(np.float32)

    idx = [i * (len(curve) - 1) / (n - 1) for i in range(n)]
    out = []
    for t in idx:
        if t <= 0:
            out.append(float(curve[0]))
            continue
        if t >= len(curve) - 1:
            out.append(float(curve[-1]))
            continue
        left = int(math.floor(t))
        right = left + 1
        r = t - left
        out.append(float(curve[left]) * (1.0 - r) + float(curve[right]) * r)
    return out





def _parse_pitch_points(pitch_points):
    """Return cent offsets from (pt_x, pt_y, pitch_string).

    Priority:
    1) pt_x / pt_y direct control points (piecewise linear)
    2) pitch_string AA/RLE
    """
    try:
        pt_x, pt_y, pitch_string = pitch_points
        if isinstance(pt_x, str) and pt_x and isinstance(pt_y, str) and pt_y:
            xs = [int(v) for v in pt_x.split(',') if v.strip()]
            ys = [int(v) for v in pt_y.split(',') if v.strip()]
            if xs and len(xs) == len(ys):
                return _interp_points(xs, ys)
    except Exception:
        pass

    return _decode_pitch_string(pitch_string)


class Renderer:
    """Renderer(note_seq)."""

    def __init__(self, mode: str = "neural", device: str = "cpu", singer: str = ""):
        self.mode = "neural"
        self.device = device
        self.singer = singer
        self.sr = 44100
        self.sample_rate = self.sr

        self.neural_renderer = self._load_neural_renderer()
        if self.neural_renderer is None:
            raise FileNotFoundError(f"[ai] neural checkpoint unavailable for singer '{singer}'")
        
        self.sr = self.neural_renderer.sample_rate
        self.sample_rate = self.sr
        self.phone_onset_ratios = {}
        self.phone_durations_ms = self._load_phone_durations()

    def _load_neural_renderer(self):
        """Locate and load an ONNX or PyTorch checkpoint without breaking template fallback."""
        from pathlib import Path

        singer_path = Path(self.singer)
        singer_name = singer_path.name if singer_path.name else ""
        ai_root = Path(__file__).resolve().parents[1]
        candidates = [
            singer_path / "onnx" / "model_meta.json",
            ai_root / "checkpoints" / singer_name / "onnx" / "model_meta.json",
            singer_path / "acoustic.pt",
            ai_root / "checkpoints" / singer_name / "acoustic.pt",
            ai_root / "checkpoints" / "acoustic.pt",
        ]
        target = next((p for p in candidates if p.exists()), None)
        if target is None:
            return None
        if target.name == "model_meta.json":
            target = target.parent.parent

        try:
            from .neural import load_neural_renderer
            return load_neural_renderer(target, self.device)
        except Exception as error:
            print(f"[ai] failed to load neural checkpoint {target}: {error}")
            return None

    def _load_phone_durations(self) -> dict[str, float]:
        """Estimate typical phone durations from the singer's TextGrid corpus."""
        from pathlib import Path
        from ai.textgrid import read_interval_tier
        from ai.phones import phone_class

        singer_path = Path(self.singer)
        candidates = [singer_path / "TextGrid", Path(__file__).resolve().parents[2] / "teto_roma" / "TextGrid"]
        textgrid_dir = next((path for path in candidates if path.is_dir()), None)
        if textgrid_dir is None:
            return {}

        durations = {}
        onset_ratios = {}
        for grid_path in textgrid_dir.glob("*.TextGrid"):
            try:
                intervals = read_interval_tier(grid_path)
            except Exception:
                continue
            for start, end, phone in intervals:
                durations.setdefault(phone, []).append((end - start) * 1000.0)
            for current, following in zip(intervals, intervals[1:]):
                start, end, phone = current
                next_start, next_end, next_phone = following
                if phone_class(phone) in {"silence", "vowel", "syllabic_nasal"}:
                    continue
                if phone_class(next_phone) not in {"vowel", "syllabic_nasal"}:
                    continue
                consonant_ms = (end - start) * 1000.0
                vowel_ms = (next_end - next_start) * 1000.0
                if consonant_ms > 0 and vowel_ms > 0:
                    ratio = consonant_ms / (consonant_ms + vowel_ms)
                    onset_ratios.setdefault((phone, next_phone), []).append(ratio)
        self.phone_onset_ratios = {
            pair: float(np.median(values))
            for pair, values in onset_ratios.items()
        }
        return {phone: float(np.median(values)) for phone, values in durations.items()}

    @staticmethod
    def _split_phoneme(phoneme: str, vocabulary: dict[str, int]) -> list[str]:
        """Split an E2S syllable into the longest sequence of trained phones."""
        phoneme = phoneme.strip().lower()
        if phoneme in vocabulary:
            return [phoneme]

        tokens = sorted(
            (token for token in vocabulary if token != "<sil>"),
            key=len,
            reverse=True,
        )
        parts = []
        offset = 0
        while offset < len(phoneme):
            token = next((item for item in tokens if phoneme.startswith(item, offset)), None)
            if token is None:
                return ["<sil>"]
            parts.append(token)
            offset += len(token)
        return parts or ["<sil>"]

    def _allocate_phone_frames(self, parts: list[str], frame_count: int) -> list[int]:
        """Allocate note frames with the shared short-note safe policy."""
        from ai.phones import allocate_phone_frames

        return allocate_phone_frames(
            parts,
            frame_count,
            self.phone_durations_ms,
            phone_onset_ratios=self.phone_onset_ratios,
        )

    def _render_neural_notes(self, notes: list[dict]):
        """Create frame-level phone and MIDI curves for the trained model."""
        if self.neural_renderer is None:
            return None

        frame_ms = self.neural_renderer.hop_length / self.sr * 1000.0
        total_ms = max(
            float(note.get("start_ms", 0.0)) + float(note.get("length_ms", 0.0))
            for note in notes
        )
        frame_count = max(1, int(math.ceil(total_ms / frame_ms)))
        midi = np.zeros(frame_count, dtype=np.float32)
        voiced = np.zeros(frame_count, dtype=np.float32)
        phonemes = ["<sil>"] * frame_count
        phone_positions = np.zeros((frame_count, 2), dtype=np.float32)
        from ai.phones import is_unvoiced

        for note in notes:
            phoneme = str(note.get("phoneme", "")).lower()
            start_ms = float(note.get("start_ms", 0.0))
            length_ms = float(note.get("length_ms", 0.0))
            start_frame = max(0, int(round(start_ms / frame_ms)))
            end_frame = min(frame_count, max(start_frame + 1, int(round((start_ms + length_ms) / frame_ms))))
            if phoneme in {"sil", "pau", "sp"}:
                continue

            cents = _resample_cents(
                _parse_pitch_points((note.get("pt_x"), note.get("pt_y"), note.get("pitch_string", ""))),
                end_frame - start_frame,
            )
            base_midi = float(max(0, min(127, int(note.get("pitch", 60)))))
            midi[start_frame:end_frame] = base_midi + np.asarray(cents, dtype=np.float32) / 100.0
            voiced[start_frame:end_frame] = 1.0

            phone_parts = self._split_phoneme(phoneme, self.neural_renderer.phone_ids)
            phone_counts = self._allocate_phone_frames(phone_parts, end_frame - start_frame)
            frame_cursor = start_frame

            for part_idx, (phone_part, phone_count) in enumerate(zip(phone_parts, phone_counts)):
                next_cursor = min(end_frame, frame_cursor + phone_count)
                segment_count = next_cursor - frame_cursor
                if segment_count > 0:
                    phonemes[frame_cursor:next_cursor] = [phone_part] * segment_count
                    if is_unvoiced(phone_part):
                        voiced[frame_cursor:next_cursor] = 0.0
                frame_cursor = next_cursor
            if frame_cursor < end_frame:
                phonemes[frame_cursor:end_frame] = [phone_parts[-1]] * (end_frame - frame_cursor)

        # Compute phone relative positions over contiguous runs so tied/melisma
        # vowels (e.g. ku -> u -> u -> u) flow as one continuous VCV gesture
        # instead of re-attacking on every pitch change.
        silence_tokens = {"", "<sil>", "sil", "sp", "pau", "SP"}
        run_start = 0
        while run_start < frame_count:
            phone = phonemes[run_start]
            run_end = run_start + 1
            while run_end < frame_count and phonemes[run_end] == phone:
                run_end += 1
            run_len = run_end - run_start
            if phone not in silence_tokens and run_len > 0:
                relative = np.linspace(0.0, 1.0, run_len, dtype=np.float32) if run_len > 1 else np.zeros(1, dtype=np.float32)
                phone_positions[run_start:run_end, 0] = relative
                phone_positions[run_start:run_end, 1] = 1.0 - relative
            run_start = run_end

        # Determine if E2S contains manual pitch curves; if so, skip inline F0 prediction
        has_manual_pitch = any(
            (note.get("pt_y") and len(str(note["pt_y"]).strip()) > 0)
            or (note.get("pitch_string") and len(str(note["pitch_string"]).strip()) > 0)
            for note in notes
        )

        # Post-process: Smooth pitch (midi) transitions across note boundaries
        # for natural legato portamento when the score does not provide manual curves.
        if not has_manual_pitch:
            boundaries = []
            for i in range(1, frame_count):
                if midi[i] > 0.0 and midi[i - 1] > 0.0 and abs(midi[i] - midi[i - 1]) > 0.05:
                    boundaries.append(i)

            original_midi = midi.copy()
            for idx_b, i in enumerate(boundaries):
                prev_b = boundaries[idx_b - 1] if idx_b > 0 else 0
                next_b = boundaries[idx_b + 1] if idx_b < len(boundaries) - 1 else frame_count

                note1_len = i - prev_b
                note2_len = next_b - i
                min_note_len = min(note1_len, note2_len)

                # Legato portamento window (~46ms to ~116ms) scaled to note length
                if min_note_len <= 3:
                    smooth_window = 1
                else:
                    smooth_window = min(5, max(2, min_note_len // 2))

                left = max(0, i - smooth_window)
                right = min(frame_count - 1, i + smooth_window)
                span = right - left
                if span > 1:
                    v_left = original_midi[left]
                    v_right = original_midi[right]
                    for idx in range(left + 1, right):
                        t = (idx - left) / span
                        blend = 0.5 * (1.0 - math.cos(math.pi * t))
                        midi[idx] = v_left * (1.0 - blend) + v_right * blend

        predict_pitch = not has_manual_pitch

        return self._render_phrases(
            midi=midi,
            phonemes=phonemes,
            voiced=voiced,
            phone_positions=phone_positions,
            predict_pitch=predict_pitch,
        )

    def _phrase_cache_dir(self):
        import os
        from pathlib import Path

        cache_env = os.environ.get("E2S_PHRASE_CACHE", "1").strip().lower()
        if cache_env in {"0", "false", "no"}:
            return None
        base_dir = getattr(self.neural_renderer, "base_dir", None)
        if base_dir is None:
            return None
        cache_dir = Path(base_dir) / "phrase_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir

    def _phrase_signature(
        self,
        midi_seg: np.ndarray,
        phonemes_seg: list[str],
        voiced_seg: np.ndarray,
        pos_seg: np.ndarray,
        predict_pitch: bool,
    ) -> str:
        import hashlib

        nr = self.neural_renderer
        voc = getattr(nr, "vocoder", None)
        voc_tag = f"{type(voc).__name__}:{getattr(voc, 'breathiness', 1.0)}:{getattr(voc, 'tension', 0.0)}"
        h = hashlib.sha256()
        h.update(type(nr).__name__.encode("utf-8"))
        h.update(voc_tag.encode("utf-8"))
        h.update(str(getattr(nr, "base_dir", "")).encode("utf-8"))
        h.update(
            f"{predict_pitch}|{nr.flow_steps}|{nr.flow_temperature}|{nr.flow_t_start}|{nr.flow_method}|"
            f"{nr.f0_steps}|{nr.f0_temperature}|{nr.f0_t_start}|{nr.f0_method}|{nr.seed}|{nr.use_prototypes}".encode(
                "utf-8"
            )
        )
        h.update(np.round(midi_seg, 3).tobytes())
        h.update(np.round(voiced_seg, 2).tobytes())
        h.update(np.round(pos_seg, 3).tobytes())
        h.update(("|".join(phonemes_seg)).encode("utf-8"))
        return h.hexdigest()[:24]

    def _render_phrases(
        self,
        midi: np.ndarray,
        phonemes: list[str],
        voiced: np.ndarray,
        phone_positions: np.ndarray,
        predict_pitch: bool,
    ) -> np.ndarray:
        """Split song by silence into phrases, cache/render each phrase, and stitch seamlessly."""
        silence_tokens = {"", "<sil>", "sil", "sp", "pau", "SP"}
        frame_count = len(phonemes)
        hop = int(self.neural_renderer.hop_length)
        total_samples = frame_count * hop

        # Locate contiguous non-silence regions (phrases)
        phrases: list[tuple[int, int]] = []
        idx = 0
        min_gap_frames = 6  # Merge tiny gaps (<70ms) into one continuous phrase
        while idx < frame_count:
            if phonemes[idx] in silence_tokens:
                idx += 1
                continue
            start = idx
            while idx < frame_count:
                if phonemes[idx] in silence_tokens:
                    gap = 0
                    while idx + gap < frame_count and phonemes[idx + gap] in silence_tokens:
                        gap += 1
                    if idx + gap < frame_count and gap < min_gap_frames:
                        idx += gap
                        continue
                    break
                idx += 1
            phrases.append((start, idx))

        if not phrases:
            return np.zeros(total_samples, dtype=np.float32)

        # If there is only 1 phrase covering almost the whole clip, run directly
        if len(phrases) == 1 and phrases[0][0] <= 8 and frame_count - phrases[0][1] <= 8:
            return self.neural_renderer.render_f0(
                midi, phonemes, voiced, phone_positions, predict_pitch=predict_pitch, normalize=True
            )

        out_wav = np.zeros(total_samples, dtype=np.float32)
        cache_dir = self._phrase_cache_dir()
        pad_frames = 4
        fade_samples = min(256, hop // 2)
        hits = 0

        jobs = []
        phrase_wavs: dict[int, np.ndarray] = {}
        for p_idx, (p_start, p_end) in enumerate(phrases):
            s = max(0, p_start - pad_frames)
            e = min(frame_count, p_end + pad_frames)
            midi_seg = midi[s:e]
            phones_seg = phonemes[s:e]
            voiced_seg = voiced[s:e]
            pos_seg = phone_positions[s:e]

            seg_wav = None
            cache_path = None
            if cache_dir is not None:
                sig = self._phrase_signature(midi_seg, phones_seg, voiced_seg, pos_seg, predict_pitch)
                cache_path = cache_dir / f"{sig}.npy"
                if cache_path.exists():
                    try:
                        seg_wav = np.load(cache_path).astype(np.float32)
                        hits += 1
                    except Exception:
                        seg_wav = None

            if seg_wav is not None:
                phrase_wavs[p_idx] = (s, e, seg_wav)
            else:
                jobs.append((p_idx, s, e, midi_seg, phones_seg, voiced_seg, pos_seg, cache_path))

        if jobs:
            import os
            from concurrent.futures import ThreadPoolExecutor

            default_workers = min(4, max(1, (os.cpu_count() or 2) // 2))
            max_workers = max(1, int(os.environ.get("E2S_WORKERS", str(default_workers))))

            def _run_job(job):
                j_idx, j_s, j_e, j_midi, j_phones, j_voiced, j_pos, j_cache = job
                wav = self.neural_renderer.render_f0(
                    j_midi,
                    j_phones,
                    j_voiced,
                    j_pos,
                    predict_pitch=predict_pitch,
                    normalize=False,
                )
                if j_cache is not None:
                    try:
                        np.save(j_cache, wav.astype(np.float32))
                    except Exception:
                        pass
                return j_idx, j_s, j_e, wav

            if max_workers > 1 and len(jobs) > 1:
                with ThreadPoolExecutor(max_workers=min(max_workers, len(jobs))) as pool:
                    for j_idx, j_s, j_e, wav in pool.map(_run_job, jobs):
                        phrase_wavs[j_idx] = (j_s, j_e, wav)
            else:
                for job in jobs:
                    j_idx, j_s, j_e, wav = _run_job(job)
                    phrase_wavs[j_idx] = (j_s, j_e, wav)

        for p_idx in range(len(phrases)):
            s, e, seg_wav = phrase_wavs[p_idx]

            # Align into song timeline with short edge fade to avoid clicks
            expected_len = (e - s) * hop
            if len(seg_wav) > expected_len:
                seg_wav = seg_wav[:expected_len]
            elif len(seg_wav) < expected_len:
                seg_wav = np.pad(seg_wav, (0, expected_len - len(seg_wav)))

            if fade_samples > 0 and len(seg_wav) > fade_samples * 2:
                fade = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
                seg_wav = seg_wav.copy()
                seg_wav[:fade_samples] *= fade
                seg_wav[-fade_samples:] *= fade[::-1]

            dst_start = s * hop
            dst_end = min(total_samples, dst_start + len(seg_wav))
            out_wav[dst_start:dst_end] += seg_wav[: dst_end - dst_start]

        if cache_dir is not None:
            print(f"[ai] phrases={len(phrases)} cache_hits={hits}")

        peak = float(np.max(np.abs(out_wav))) if len(out_wav) else 0.0
        if peak > 0.0:
            out_wav = out_wav / peak * 0.95
        return out_wav.astype(np.float32)

    def render_notes(self, notes: list[dict], bpm: float = 120.0):
        if not notes:
            return np.zeros(0, dtype=np.float32) if np is not None else [0.0]

        neural_wav = self._render_neural_notes(notes)
        if neural_wav is not None:
            return neural_wav

        raise RuntimeError("[ai] neural rendering failed to produce waveform")
