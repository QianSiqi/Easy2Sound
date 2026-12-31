#!/usr/bin/env python3
"""Train F0 Predictor model to generate natural vibrato and slides as deviations from baseline MIDI."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Add current directory to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai.f0_model import F0Predictor, FlowF0Predictor

class F0Dataset(Dataset):
    def __init__(
        self,
        feature_files: list[Path],
        segment_frames: int = 128,
        samples_per_file: int = 16,
        local_to_target_id: dict[int, int] | None = None,
    ):
        self.segment_frames = segment_frames
        self.samples_per_file = samples_per_file
        
        print(f"[F0 dataset] Caching {len(feature_files)} files in RAM...")
        self.cached_payloads = []
        for path in feature_files:
            payload = np.load(path)
            phones = payload["phones"].astype(np.int64)
            features = payload["features"].astype(np.float32) # [T, 4] -> [true_log_f0, voiced, rel_0, rel_1]
            
            # Map phones to target vocabulary if mapping is provided
            if local_to_target_id is not None:
                phones = np.array([local_to_target_id.get(pid, 0) for pid in phones], dtype=np.int64)
                
            # Compute baseline F0
            baseline_f0 = self.build_baseline_f0(phones, features)
            
            self.cached_payloads.append({
                "phones": phones,
                "features": features,
                "baseline_f0": baseline_f0,
            })
            
    def build_baseline_f0(self, phones: np.ndarray, features: np.ndarray) -> np.ndarray:
        true_log_f0 = features[:, 0]
        voiced = features[:, 1]
        baseline = np.zeros_like(true_log_f0)
        T = len(phones)
        start = 0
        while start < T:
            phone = phones[start]
            end = start + 1
            while end < T and phones[end] == phone:
                end += 1
            
            seg_voiced = voiced[start:end]
            seg_f0 = true_log_f0[start:end]
            active_f0 = seg_f0[seg_voiced > 0]
            if len(active_f0) > 0:
                baseline[start:end] = np.median(active_f0)
            else:
                baseline[start:end] = 0.0
            start = end
        return baseline

    def __len__(self) -> int:
        return len(self.cached_payloads) * self.samples_per_file

    def __getitem__(self, index: int):
        file_idx = index // self.samples_per_file
        sample_idx = index % self.samples_per_file
        
        payload = self.cached_payloads[file_idx]
        phones = payload["phones"]
        features = payload["features"]
        baseline_f0 = payload["baseline_f0"]
        T = len(phones)
        
        if T < self.segment_frames:
            pad = self.segment_frames - T
            phones = np.pad(phones, (0, pad))
            features = np.pad(features, ((0, pad), (0, 0)))
            baseline_f0 = np.pad(baseline_f0, (0, pad))
        else:
            max_start = T - self.segment_frames
            start = random.randint(0, max_start)
            phones = phones[start : start + self.segment_frames]
            features = features[start : start + self.segment_frames]
            baseline_f0 = baseline_f0[start : start + self.segment_frames]
            
        # Reconstruct inputs:
        # Input features for F0 predictor: [voiced, rel_pos_0, rel_pos_1] (total 3 channels)
        in_feats = np.stack([features[:, 1], features[:, 2], features[:, 3]], axis=-1)
        
        # Target: true_log_f0 - baseline_log_f0 (deviation)
        target_deviation = features[:, 0] - baseline_f0
        voiced_mask = features[:, 1]
        
        return (
            torch.from_numpy(phones),
            torch.from_numpy(in_feats),
            torch.from_numpy(target_deviation),
            torch.from_numpy(voiced_mask),
        )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--singer", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--feature-dir",
        default="",
        help="Feature cache directory (defaults to the singer checkpoint directory).",
    )
    parser.add_argument(
        "--phones", default="", help="Phone vocabulary used by the acoustic model."
    )
    parser.add_argument("--target-vocab", default="", help="Path to phones.json of the target singer to map vocabulary to")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--segment-frames", type=int, default=128)
    parser.add_argument("--samples-per-file", type=int, default=16)
    parser.add_argument(
        "--model-type",
        choices=("flow", "flow-lite", "deterministic"),
        default="flow-lite",
        help="F0 predictor architecture: 'flow-lite', 'flow', or 'deterministic'.",
    )
    parser.add_argument("--lite", action="store_true", help="Use lightweight separable flow preset")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    
    device_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(device_str)

    script_dir = Path(__file__).resolve().parent
    singer_path = Path(args.singer)
    if not singer_path.is_absolute():
        singer_path = (Path.cwd() / singer_path).resolve()
    singer_name = singer_path.name
    output_path = Path(args.output)
    if not output_path.is_absolute():
        cwd_candidate = (Path.cwd() / output_path).resolve()
        script_candidate = (script_dir / output_path).resolve()
        output_path = cwd_candidate if cwd_candidate.parent.exists() else script_candidate
    default_ckpt_dir = output_path.parent
    if not (default_ckpt_dir / "phones.json").exists():
        default_ckpt_dir = script_dir / "checkpoints" / singer_name
    ckpt_dir = default_ckpt_dir
    if args.feature_dir:
        feature_arg = Path(args.feature_dir)
        if feature_arg.is_absolute():
            features_dir = feature_arg
        else:
            cwd_features = (Path.cwd() / feature_arg).resolve()
            script_features = (script_dir / feature_arg).resolve()
            features_dir = cwd_features if cwd_features.exists() else script_features
    else:
        features_dir = ckpt_dir / "features"
    feature_files = sorted(features_dir.glob("*.npz"))
    
    if not feature_files:
        print(f"[ERROR] No cached features found in {features_dir}. Please train acoustic model first!")
        sys.exit(1)
        
    local_vocab_path = Path(args.phones).resolve() if args.phones else ckpt_dir / "phones.json"
    with open(local_vocab_path, "r", encoding="utf-8") as f:
        local_vocab = json.load(f)
        
    # Vocabulary mapping
    local_to_target_id = None
    phone_ids = local_vocab
    
    if args.target_vocab:
        target_vocab_path = Path(args.target_vocab).resolve()
        if target_vocab_path.exists():
            with open(target_vocab_path, "r", encoding="utf-8") as f:
                target_vocab = json.load(f)
            # Create mapping local ID -> target ID
            local_to_target_id = {
                local_id: target_vocab.get(phone, 0)
                for phone, local_id in local_vocab.items()
            }
            phone_ids = target_vocab
            print(f"[train F0] Mapping local vocabulary ({len(local_vocab)} phones) to target vocabulary ({len(target_vocab)} phones)")
        else:
            print(f"[WARN] Target vocabulary path {target_vocab_path} not found, skipping vocabulary mapping.")
            
    dataset = F0Dataset(feature_files, args.segment_frames, args.samples_per_file, local_to_target_id)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, pin_memory=device.type == "cuda")
    
    is_flow = args.model_type in ("flow", "flow-lite")
    use_lite = args.lite or args.model_type == "flow-lite"
    if is_flow:
        model = FlowF0Predictor(
            num_phones=len(phone_ids),
            hidden_size=96 if use_lite else 128,
            denoiser_channels=64 if use_lite else 96,
            denoiser_layers=4 if use_lite else 6,
            separable=use_lite,
        ).to(device)
        voiced_devs = []
        for payload in dataset.cached_payloads:
            feats = payload["features"]
            mask = feats[:, 1] > 0.5
            if mask.any():
                dev = np.clip(feats[:, 0][mask] - payload["baseline_f0"][mask], -0.35, 0.35)
                voiced_devs.append(dev)
        if voiced_devs:
            all_devs = np.concatenate(voiced_devs, axis=0)
            model.set_dev_stats(float(all_devs.mean()), float(all_devs.std()))
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
        criterion = nn.L1Loss()
    else:
        model = F0Predictor(num_phones=len(phone_ids)).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
        criterion = nn.MSELoss()
    
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[train F0] training {args.model_type} ({param_count/1e3:.1f}K params) F0 predictor device={device} epochs={args.epochs}")
    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = torch.zeros((), device=device)
        steps = 0
        for phones_b, feats_b, target_b, mask_b in loader:
            phones_b = phones_b.to(device, non_blocking=True)
            feats_b = feats_b.to(device, non_blocking=True)
            target_b = target_b.to(device, non_blocking=True)
            mask_b = mask_b.to(device, non_blocking=True)
            
            # Loss only on voiced frames
            voiced_indices = mask_b > 0.5
            if voiced_indices.any():
                if is_flow:
                    v_pred, v_target, coarse_dev, clipped_target = model.forward_train(
                        phones_b, feats_b, target_b
                    )
                    flow_loss = criterion(v_pred[voiced_indices], v_target[voiced_indices])
                    coarse_loss = criterion(coarse_dev[voiced_indices], clipped_target[voiced_indices])
                    loss = flow_loss + 0.5 * coarse_loss
                else:
                    pred = model(phones_b, feats_b)
                    loss = criterion(pred[voiced_indices], target_b[voiced_indices])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.detach()
                steps += 1
                
        avg_loss = (total_loss / max(1, steps)).item()
        if epoch % 5 == 0 or epoch == 1:
            print(f"[train F0] epoch {epoch:03d}/{args.epochs} loss={avg_loss:.5f}")
            
    # Save checkpoint
    out_path = output_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": model.config(),
        # Store the exact embedding vocabulary so inference can map labels by
        # token instead of assuming the acoustic and F0 models share ID order.
        "phone_ids": phone_ids,
        "feature_dir": str(features_dir),
    }
    torch.save(checkpoint, out_path)
    print(f"[train F0] checkpoint saved to {out_path}")

if __name__ == "__main__":
    main()
