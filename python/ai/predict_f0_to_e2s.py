#!/usr/bin/env python3
"""Predict F0 using trained neural model and write it back to the .e2s file as UTAU pitch curves."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

# Add current directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai.f0_model import FlowF0Predictor, apply_f0_deviation, build_f0_model
from ai.phones import allocate_phone_frames, is_unvoiced, phone_class
from read_e2s import ticks_to_ms, note_name_to_midi

def parse_e2s_file(path: Path) -> tuple[dict[str, str], list[dict[str, str]]]:
    header = {}
    notes = []
    header_done = False
    
    with open(path, "r", encoding="utf-8-sig") as f:
        lines = f.readlines()
        
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if not header_done:
            if line.endswith(":"):
                header_done = True
                notes.append({})
                continue
            key, _, val = line.partition("=")
            header[key.strip()] = val.strip()
            continue
            
        if line.endswith(":"):
            notes.append({})
            continue
            
        key, _, val = line.partition("=")
        notes[-1][key.strip()] = val.strip()
        
    return header, notes

def write_e2s_file(path: Path, header: dict[str, str], notes: list[dict[str, str]]) -> None:
    lines = []
    for k, v in header.items():
        lines.append(f"{k}={v}")
    for idx, note in enumerate(notes, start=1):
        lines.append(f"{idx}:")
        for k, v in note.items():
            lines.append(f"{k}={v}")
            
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines) + "\n")

def split_phoneme(phoneme: str, vocabulary: dict[str, int]) -> list[str]:
    phoneme = phoneme.strip().lower()
    if phoneme in vocabulary:
        return [phoneme]
    tokens = sorted((token for token in vocabulary if token != "<sil>"), key=len, reverse=True)
    parts = []
    offset = 0
    while offset < len(phoneme):
        token = next((item for item in tokens if phoneme.startswith(item, offset)), None)
        if token is None:
            return ["<sil>"]
        parts.append(token)
        offset += len(token)
    return parts or ["<sil>"]

def load_phone_durations(singer_path: Path) -> tuple[dict[str, float], dict[tuple[str, str], float]]:
    from ai.textgrid import read_interval_tier
    textgrid_dir = singer_path / "TextGrid"
    if not textgrid_dir.is_dir():
        return {}, {}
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
    return (
        {phone: float(np.median(values)) for phone, values in durations.items()},
        {pair: float(np.median(values)) for pair, values in onset_ratios.items()},
    )

def main():
    parser = argparse.ArgumentParser(description="Predict F0 and write back to E2S file")
    parser.add_argument("e2s_file", help="Path to the E2S file to modify in-place")
    parser.add_argument("--steps", type=int, default=12, help="Flow Matching ODE sampling steps")
    parser.add_argument("--temperature", type=float, default=0.8, help="Stochastic sampling temperature (0 = deterministic)")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for reproducible sampling")
    args = parser.parse_args()
    
    e2s_path = Path(args.e2s_file).resolve()
    if not e2s_path.exists():
        print(f"[ERROR] E2S file {e2s_path} does not exist!")
        sys.exit(1)
        
    header, notes = parse_e2s_file(e2s_path)
    
    # Locate singer and model checkpoints
    singer_val = header.get("singer", "teto_roma_vcv")
    singer_path = Path(singer_val)
    if not singer_path.is_absolute():
        singer_path = Path(__file__).resolve().parents[1] / singer_val
        
    singer_name = singer_path.name
    ckpt_dir = Path(__file__).resolve().parents[1] / "ai" / "checkpoints" / singer_name
    
    f0_ckpt_path = ckpt_dir / "f0_predictor.pt"
    phones_path = ckpt_dir / "phones.json"
    
    if not f0_ckpt_path.exists():
        print(f"[ERROR] F0 predictor checkpoint {f0_ckpt_path} not found. Please train it first!")
        sys.exit(1)
        
    with open(phones_path, "r", encoding="utf-8") as f:
        phone_ids = json.load(f)
        
    # Load F0 predictor model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(f0_ckpt_path, map_location=device)
    config = checkpoint.get("config", {})
    f0_predictor = build_f0_model(config).to(device)
    f0_predictor.load_state_dict(checkpoint["model_state_dict"])
    f0_predictor.eval()
    is_flow_f0 = isinstance(f0_predictor, FlowF0Predictor)
    f0_phone_ids = checkpoint.get("phone_ids", phone_ids)
    f0_silence_id = int(f0_phone_ids.get("<sil>", 0))
    model_kind = "flow" if is_flow_f0 else "deterministic"
    print(f"[ai F0] Loaded {model_kind} model from {f0_ckpt_path} on {device}")
    
    # 1. Build chronological notes list with timing
    ai_notes = []
    start_ms = 0.0
    global_tempo = float(header.get("tempo", "120"))
    
    for note in notes:
        phoneme = note.get("phoneme", note.get("lyric", "")).lower()
        length_ticks = int(float(note.get("length", "480")))
        note_tempo = float(note.get("tempo", global_tempo))
        length_ms = ticks_to_ms(length_ticks, note_tempo)
        
        try:
            pitch_midi = int(note.get("NoteNum", note.get("note_num", "")))
        except (ValueError, TypeError):
            pitch_midi = note_name_to_midi(note.get("pitch", "C4"))
            
        ai_notes.append({
            "start_ms": start_ms,
            "length_ms": length_ms,
            "phoneme": phoneme,
            "pitch": pitch_midi,
            "tempo": note_tempo,
            "length_ticks": length_ticks
        })
        start_ms += length_ms
        
    # 2. Build model features
    frame_ms = (512 / 44100) * 1000.0 # ~11.61 ms
    total_ms = start_ms
    frame_count = max(1, int(round(total_ms / frame_ms)))
    
    midi = np.zeros(frame_count, dtype=np.float32)
    voiced = np.zeros(frame_count, dtype=np.float32)
    phonemes = ["<sil>"] * frame_count
    
    phone_durations, phone_onset_ratios = load_phone_durations(singer_path)
    
    for note in ai_notes:
        phoneme = note["phoneme"]
        if phoneme in {"sil", "pau", "sp"}:
            continue
        s_ms = note["start_ms"]
        l_ms = note["length_ms"]
        start_frame = max(0, int(round(s_ms / frame_ms)))
        end_frame = min(frame_count, max(start_frame + 1, int(round((s_ms + l_ms) / frame_ms))))
        
        midi[start_frame:end_frame] = note["pitch"]
        voiced[start_frame:end_frame] = 1.0
        
        phone_parts = split_phoneme(phoneme, phone_ids)
        phone_counts = allocate_phone_frames(
            phone_parts,
            end_frame - start_frame,
            phone_durations,
            phone_onset_ratios=phone_onset_ratios,
        )
        
        frame_cursor = start_frame
        for phone_part, phone_count in zip(phone_parts, phone_counts):
            next_cursor = min(end_frame, frame_cursor + phone_count)
            segment_count = next_cursor - frame_cursor
            if segment_count > 0:
                phonemes[frame_cursor:next_cursor] = [phone_part] * segment_count
                if is_unvoiced(phone_part):
                    voiced[frame_cursor:next_cursor] = 0.0
            frame_cursor = next_cursor
            
    # Apply relative positions
    phone_positions = np.zeros((frame_count, 2), dtype=np.float32)
    silence_tokens = {"", "<sil>", "sil", "sp", "pau", "SP"}
    start = 0
    while start < frame_count:
        phone = phonemes[start]
        end = start + 1
        while end < frame_count and phonemes[end] == phone:
            end += 1
        segment_len = end - start
        if phone in silence_tokens:
            relative = np.zeros(segment_len, dtype=np.float32)
        else:
            relative = np.linspace(0.0, 1.0, segment_len, dtype=np.float32)
        phone_positions[start:end, 0] = relative
        phone_positions[start:end, 1] = 1.0 - relative
        start = end
        
    # 3. Predict log-F0 deviation
    # Input features for F0 predictor: [voiced, rel_pos_0, rel_pos_1] (total 3 channels)
    f0_in_feats = np.stack([voiced, phone_positions[:, 0], phone_positions[:, 1]], axis=-1)
    f0_phone_id_values = [f0_phone_ids.get(p, f0_silence_id) for p in phonemes]
    f0_phone_tensor = torch.from_numpy(np.array(f0_phone_id_values)).unsqueeze(0).to(device).long()
    f0_feat_tensor = torch.from_numpy(f0_in_feats).unsqueeze(0).to(device).float()
    
    with torch.inference_mode():
        if is_flow_f0:
            pred_deviation = (
                f0_predictor.sample(
                    f0_phone_tensor,
                    f0_feat_tensor,
                    steps=args.steps,
                    temperature=args.temperature,
                    seed=args.seed,
                )
                .squeeze(0)
                .cpu()
                .numpy()
            )
        else:
            pred_deviation = f0_predictor(f0_phone_tensor, f0_feat_tensor).squeeze(0).cpu().numpy()
        
    # Apply the bounded and smoothed predictor residual in cents.
    pred_midi = apply_f0_deviation(midi, pred_deviation, voiced)
    
    # Interpolate predicted MIDI pitch across unvoiced frames to ensure a smooth, continuous UTAU curve
    voiced_indices = np.where(voiced > 0.0)[0]
    if len(voiced_indices) > 0:
        # Pre-fill boundaries
        pred_midi[:voiced_indices[0]] = pred_midi[voiced_indices[0]]
        pred_midi[voiced_indices[-1]:] = pred_midi[voiced_indices[-1]]
        # Linearly interpolate gaps
        for idx in range(len(voiced_indices) - 1):
            left = voiced_indices[idx]
            right = voiced_indices[idx + 1]
            if right - left > 1:
                pred_midi[left+1:right] = np.interp(
                    np.arange(left+1, right),
                    [left, right],
                    [pred_midi[left], pred_midi[right]]
                )
    
    # 4. Map back to note tick coordinates and write to notes list
    for note_idx, note in enumerate(ai_notes):
        phoneme = note["phoneme"]
        if phoneme in {"sil", "pau", "sp"}:
            # Keep original or clear pitch bends for silent notes
            if "pt_x" in notes[note_idx]:
                del notes[note_idx]["pt_x"]
            if "pt_y" in notes[note_idx]:
                del notes[note_idx]["pt_y"]
            continue
            
        note_length_ticks = note["length_ticks"]
        note_tempo = note["tempo"]
        note_pitch = note["pitch"]
        note_start_ms = note["start_ms"]
        
        # Sample points every 48 ticks (standard UTAU grid resolution)
        step = 48
        if note_length_ticks < step:
            ticks = [0, note_length_ticks]
        else:
            ticks = list(range(0, note_length_ticks + 1, step))
            if ticks[-1] != note_length_ticks:
                ticks.append(note_length_ticks)
                
        cents = []
        note_start_frame = max(0, int(round(note_start_ms / frame_ms)))
        note_end_frame = min(
            frame_count,
            max(note_start_frame + 1, int(round((note_start_ms + ticks_to_ms(note_length_ticks, note_tempo)) / frame_ms))),
        )
        for tick in ticks:
            offset_ms = ticks_to_ms(tick, note_tempo)
            abs_ms = note_start_ms + offset_ms
            # The tick at note_length_ticks is exactly the next note's start.
            # Clamp it to this note's final frame so the next pitch cannot be
            # written as a large, spurious endpoint bend on the current note.
            frame_idx = int(round(abs_ms / frame_ms))
            frame_idx = min(note_end_frame - 1, max(note_start_frame, frame_idx))
            
            p_midi = pred_midi[frame_idx]
            # Convert to cents deviation from note pitch
            cent_val = int(round((p_midi - note_pitch) * 100.0))
            cents.append(cent_val)
            
        notes[note_idx]["pt_x"] = ",".join(str(t) for t in ticks)
        notes[note_idx]["pt_y"] = ",".join(str(c) for c in cents)
        
    # Save modified E2S file in-place
    write_e2s_file(e2s_path, header, notes)
    print(f"[ai F0] Successfully predicted and wrote pitch curves to {e2s_path.name}!")

if __name__ == "__main__":
    main()
