#!/usr/bin/env python3
"""Train the phone + F0 conditioned Easy2Sound acoustic model."""

from __future__ import annotations

import argparse
import json
import random
import os

# Set native-library defaults before importing NumPy/PyTorch.
for _thread_env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_env, "4")
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as functional
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm.auto import tqdm

try:
    from .audio import HOP_LENGTH, N_MELS, SAMPLE_RATE, extract_features, load_audio
    from .model import F0AcousticModel, FlowAcousticModel
    from .phones import duration_limit_ms, loss_weight
    from .textgrid import read_interval_tier
except ImportError:
    from audio import HOP_LENGTH, N_MELS, SAMPLE_RATE, extract_features, load_audio
    from model import F0AcousticModel, FlowAcousticModel
    from phones import duration_limit_ms, loss_weight
    from textgrid import read_interval_tier


SILENCE_TOKENS = {"", "<sil>", "sil", "sp", "pau", "SP", "<pau>"}


class SegmentDataset(Dataset):
    def __init__(
        self,
        feature_files: list[Path],
        phone_ids: dict[str, int],
        segment_frames: int = 128,
        samples_per_file: int = 16,
    ):
        self.feature_files = feature_files
        self.segment_frames = segment_frames
        self.samples_per_file = samples_per_file
        
        vowel_tokens = {"a", "i", "u", "e", "o", "N"}
        vowel_ids_set = {phone_ids[v] for v in vowel_tokens if v in phone_ids}
        
        # Cache all files in memory and dynamically stretch vowels to simulate long notes (ASD)
        print(f"[dataset] Caching and stretching {len(feature_files)} feature files in RAM...")
        self.cached_payloads = []
        self.padded_payloads = {}
        for path in feature_files:
            payload = np.load(path)
            phones = payload["phones"].astype(np.int64)
            features = payload["features"].astype(np.float32)
            weights = payload["weights"].astype(np.float32)
            mel = payload["mel"].astype(np.float32)
            
            # Find vowel frame indices
            v_indices = [idx for idx, pid in enumerate(phones) if pid in vowel_ids_set]
            if len(phones) < 150 and len(v_indices) > 5:
                # We found a vowel segment in a short CV file!
                v_start = v_indices[0]
                v_end = v_indices[-1] + 1
                
                # Stretch the middle of the vowel segment (excluding the boundary frames)
                mid_start = v_start + 2
                mid_end = max(mid_start + 1, v_end - 2)
                if mid_end > mid_start:
                    repeat_factor = 5  # Stretch factor
                    prefix_phones = phones[:mid_start]
                    vowel_phones = np.repeat(phones[mid_start:mid_end], repeat_factor, axis=0)
                    postfix_phones = phones[mid_end:]
                    phones_new = np.concatenate([prefix_phones, vowel_phones, postfix_phones])
                    
                    features_new = np.concatenate([
                        features[:mid_start],
                        np.repeat(features[mid_start:mid_end], repeat_factor, axis=0),
                        features[mid_end:]
                    ], axis=0)
                    
                    weights_new = np.concatenate([
                        weights[:mid_start],
                        np.repeat(weights[mid_start:mid_end], repeat_factor, axis=0),
                        weights[mid_end:]
                    ])
                    
                    mel_new = np.concatenate([
                        mel[:mid_start],
                        np.repeat(mel[mid_start:mid_end], repeat_factor, axis=0),
                        mel[mid_end:]
                    ], axis=0)
                    
                    # Recompute relative positions in the stretched vowel with Attack-Sustain-Decay (ASD)
                    new_v_indices = [idx for idx, pid in enumerate(phones_new) if pid in vowel_ids_set]
                    if new_v_indices:
                        nv_start = new_v_indices[0]
                        nv_end = new_v_indices[-1] + 1
                        nv_len = nv_end - nv_start
                        if nv_len > 1:
                            rel = np.zeros(nv_len, dtype=np.float32)
                            if nv_len <= 20:
                                rel = np.linspace(0.0, 1.0, nv_len, dtype=np.float32)
                            else:
                                rel[:10] = np.linspace(0.0, 0.5, 10, dtype=np.float32)
                                rel[-10:] = np.linspace(0.5, 1.0, 10, dtype=np.float32)
                                rel[10:-10] = 0.5
                            features_new[nv_start:nv_end, 2] = rel
                            features_new[nv_start:nv_end, 3] = 1.0 - rel
                            
                    phones = phones_new
                    features = features_new
                    weights = weights_new
                    mel = mel_new
            
            self.cached_payloads.append({
                "phones": phones,
                "features": features,
                "weights": weights,
                "mel": mel,
            })
        print("[dataset] Caching and stretching completed.")

    def __len__(self) -> int:
        return len(self.feature_files) * self.samples_per_file

    def __getitem__(self, index: int):
        file_index = index // self.samples_per_file
        sample_index = index % self.samples_per_file
        payload = self.cached_payloads[file_index]
        phones = payload["phones"]
        features = payload["features"]
        weights = payload["weights"]
        mel = payload["mel"]

        if len(features) < self.segment_frames:
            if file_index not in self.padded_payloads:
                pad = self.segment_frames - len(features)
                self.padded_payloads[file_index] = (
                    torch.from_numpy(np.pad(phones, (0, pad))),
                    torch.from_numpy(np.pad(features, ((0, pad), (0, 0)))),
                    torch.from_numpy(np.pad(weights, (0, pad))),
                    torch.from_numpy(np.pad(mel, ((0, pad), (0, 0)), constant_values=-11.5)),
                )
            return self.padded_payloads[file_index]
        else:
            max_start = len(features) - self.segment_frames
            if sample_index < self.samples_per_file // 2:
                # Over-sample the beginning, where these CV/VCV files place consonants.
                boundary_window = min(max_start, max(0, self.segment_frames // 4))
                start = random.randint(0, boundary_window) if boundary_window > 0 else 0
            else:
                start = random.randint(0, max_start)
            phones = phones[start : start + self.segment_frames]
            features = features[start : start + self.segment_frames]
            weights = weights[start : start + self.segment_frames]
            mel = mel[start : start + self.segment_frames]

        return (
            torch.from_numpy(phones),
            torch.from_numpy(features),
            torch.from_numpy(weights),
            torch.from_numpy(mel),
        )


def collect_pairs(singer_dirs: list[Path], textgrid_dir: Path = None) -> list[tuple[Path, Path]]:
    pairs = []
    for s_dir in singer_dirs:
        tg_dir = textgrid_dir if textgrid_dir and textgrid_dir.exists() else s_dir / "TextGrid"
        for wav_path in sorted(s_dir.glob("*.wav")):
            grid_path = tg_dir / f"{wav_path.stem}.TextGrid"
            if grid_path.exists():
                pairs.append((wav_path, grid_path))

    if not pairs:
        raise FileNotFoundError(
            f"No matching WAV/TextGrid pairs found in: {[str(d) for d in singer_dirs]}"
        )
    return pairs


def build_vocabulary(pairs: list[tuple[Path, Path]]) -> dict[str, int]:
    labels = set()
    for _, grid_path in pairs:
        labels.update(label for _, _, label in read_interval_tier(grid_path) if label)
    ordered = ["<sil>"] + sorted(label for label in labels if label not in SILENCE_TOKENS)
    return {label: index for index, label in enumerate(ordered)}


def phones_to_frames(
    intervals: list[tuple[float, float, str]],
    frame_count: int,
    phone_ids: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    result = np.zeros(frame_count, dtype=np.int64)
    positions = np.zeros((frame_count, 2), dtype=np.float32)
    weights = np.ones(frame_count, dtype=np.float32)
    frame_seconds = HOP_LENGTH / SAMPLE_RATE

    for start, end, label in intervals:
        token = "<sil>" if label in SILENCE_TOKENS else label
        token_id = phone_ids.get(token, 0)
        first = max(0, int(np.floor(start / frame_seconds)))
        last = min(frame_count, max(first + 1, int(np.ceil(end / frame_seconds))))
        count = last - first
        result[first:last] = token_id
        if count > 1:
            relative = np.linspace(0.0, 1.0, count, dtype=np.float32)
        else:
            relative = np.zeros(1, dtype=np.float32)
        positions[first:last, 0] = relative
        positions[first:last, 1] = 1.0 - relative
        duration_ms = (end - start) * 1000.0
        if duration_ms <= duration_limit_ms(token):
            weights[first:last] = loss_weight(token)
    return result, positions, weights


def cache_features(
    pairs: list[tuple[Path, Path]],
    cache_dir: Path,
    phone_ids: dict[str, int],
) -> list[Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_version = f"sharp-uv-delta-v8_sr{SAMPLE_RATE}_hop{HOP_LENGTH}_mel{N_MELS}"
    version_path = cache_dir / "version.txt"
    if not version_path.exists() or version_path.read_text(encoding="utf-8").strip() != cache_version:
        for stale_path in cache_dir.glob("*.npz"):
            stale_path.unlink()
        version_path.write_text(cache_version, encoding="utf-8")
    output = []

    for wav_path, grid_path in pairs:
        cache_path = cache_dir / f"{wav_path.stem}.npz"
        needs_audio = (
            not cache_path.exists()
            or cache_path.stat().st_mtime < wav_path.stat().st_mtime
        )
        needs_grid = needs_audio or cache_path.stat().st_mtime < grid_path.stat().st_mtime
        if needs_audio:
            print(f"[prep] {wav_path.name}", flush=True)
            wav = load_audio(wav_path)
            features, mel = extract_features(wav)
            phones, positions, weights = phones_to_frames(
                read_interval_tier(grid_path), len(features), phone_ids
            )
            n_frames = min(len(phones), len(features), len(mel))
            np.savez_compressed(
                cache_path,
                phones=phones[:n_frames],
                features=np.concatenate([features[:n_frames], positions[:n_frames]], axis=-1),
                weights=weights[:n_frames],
                mel=mel[:n_frames],
            )
        elif needs_grid:
            with np.load(cache_path) as existing:
                audio_features = existing["features"][:, :2].astype(np.float32)
                mel = existing["mel"].astype(np.float32)
            phones, positions, weights = phones_to_frames(
                read_interval_tier(grid_path), len(audio_features), phone_ids
            )
            n_frames = min(len(phones), len(audio_features), len(mel))
            np.savez_compressed(
                cache_path,
                phones=phones[:n_frames],
                features=np.concatenate([audio_features[:n_frames], positions[:n_frames]], axis=-1),
                weights=weights[:n_frames],
                mel=mel[:n_frames],
            )
        output.append(cache_path)

    return output


@torch.no_grad()
def initialize_coarse(model, dataset, device):
    """Fit the final linear layer to a bounded sample of real encoder states."""
    indices = np.random.default_rng(42).permutation(len(dataset.feature_files))[:512]
    width = model.coarse_projection[-1].in_features
    gram = torch.zeros(width + 1, width + 1, device=device)
    cross = torch.zeros(width + 1, N_MELS, device=device)
    for start in range(0, len(indices), 32):
        rows = [dataset[int(i) * dataset.samples_per_file] for i in indices[start:start+32]]
        ids, features, weights, mel = [torch.stack(x).to(device) for x in zip(*rows)]
        encoded, _, _ = model.encode(ids, features)
        hidden = model.coarse_projection[:-1](encoded).flatten(0, 1)
        x = functional.pad(hidden, (0, 1), value=1.)
        xt = (x * (weights.flatten() > 0)[:, None]).T
        gram += xt @ x
        cross += xt @ mel.flatten(0, 1)
    # Ridge regularization limits sensitivity to changes in the encoder.
    gram.diagonal()[:-1].add_(gram[-1, -1] * 0.0005)
    gram[-1, -1] += 1e-5
    fit = torch.linalg.solve(gram.double(), cross.double()).float()
    model.coarse_projection[-1].weight.copy_(fit[:-1].T)
    model.coarse_projection[-1].bias.copy_(fit[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Easy2Sound phone + F0 acoustic model")
    parser.add_argument("--singer", required=True, help="Directory with per-syllable WAV files")
    parser.add_argument("--textgrid-dir", default="", help="Directory containing matching TextGrid files")
    parser.add_argument("--output", required=True, help="Checkpoint file path")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--segment-frames", type=int, default=128)
    parser.add_argument("--samples-per-file", type=int, default=16)
    parser.add_argument("--balance-language-prefix", action="store_true",
                        help="Sample ja_/en_/yue_ files equally per epoch")
    parser.add_argument("--hidden-size", type=int, default=192)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--phone-embedding-size", type=int, default=64)
    parser.add_argument(
        "--model-type",
        choices=("flow", "flow-lite", "deterministic"),
        default="flow-lite",
        help="Acoustic model architecture: 'flow-lite' (lightweight separable flow), 'flow', or 'deterministic'.",
    )
    parser.add_argument("--denoiser-channels", type=int, default=192)
    parser.add_argument("--denoiser-layers", type=int, default=12)
    parser.add_argument("--lite", action="store_true", help="Use lightweight separable flow preset (~80%% smaller/faster)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=4, help="CPU thread limit for preprocessing and training")
    parser.add_argument("--tensorboard", action="store_true", help="Write TensorBoard logs")
    parser.add_argument("--log-dir", type=Path, default=Path("runs"), help="TensorBoard log directory relative to the working directory")
    parser.add_argument("--init-from", type=Path, help="Fine-tune a compatible acoustic checkpoint")
    parser.add_argument("--resume", action="store_true", help="Resume model and optimizer state from --output checkpoint")
    args = parser.parse_args()
    if args.resume and args.init_from:
        parser.error("--resume and --init-from cannot be combined")
    if args.resume and not Path(args.output).is_file():
        parser.error(f"Resume checkpoint not found: {args.output}")
    if args.init_from and args.init_from.resolve().parent == Path(args.output).resolve().parent:
        parser.error("Choose a separate output directory for fine-tuning")
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be at least 1")
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(min(2, args.cpu_threads))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.cpu_threads)
    try:
        from threadpoolctl import threadpool_limits
        native_thread_limit = threadpool_limits(limits=args.cpu_threads)
    except ImportError:
        native_thread_limit = None
    print(f"[train] CPU threads={args.cpu_threads}; data workers={args.num_workers}", flush=True)

    singer_dirs = [Path(s.strip()).resolve() for s in args.singer.split(",") if s.strip()]
    textgrid_dir = Path(args.textgrid_dir).resolve() if args.textgrid_dir else None
    output_path = Path(args.output).resolve()
    pairs = collect_pairs(singer_dirs, textgrid_dir)
    phone_ids = build_vocabulary(pairs)
    assert min(phone_ids.values()) == 0, f"Vocabulary must start at 0, got {min(phone_ids.values())}"
    assert max(phone_ids.values()) == len(phone_ids) - 1, f"Vocabulary must be continuous 0..{len(phone_ids)-1}, got max {max(phone_ids.values())}"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    (output_path.parent / "phones.json").write_text(
        json.dumps(phone_ids, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    feature_files = cache_features(pairs, output_path.parent / "features", phone_ids)

    device_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(device_str)
    resume_checkpoint = None
    start_epoch = 1
    if args.resume:
        resume_checkpoint = torch.load(output_path, map_location="cpu", weights_only=True)
        if resume_checkpoint.get("phone_ids") != phone_ids:
            raise ValueError("Resume checkpoint phone vocabulary differs from the current training data")
        if resume_checkpoint.get("model_config") != (resume_checkpoint.get("model_config") or {}):
            raise ValueError("Invalid checkpoint model configuration")
        if args.epochs <= int(resume_checkpoint.get("epoch", 0)):
            raise ValueError("--epochs must be greater than the checkpoint epoch")
        start_epoch = int(resume_checkpoint["epoch"]) + 1
    use_cuda = device.type == "cuda"
    precision = args.precision
    if precision == "auto":
        precision = "bf16" if use_cuda and torch.cuda.is_bf16_supported() else "fp32"
    if precision != "fp32" and not use_cuda:
        raise ValueError("Mixed precision training requires CUDA; use --precision fp32 on CPU")
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and precision == "fp16")
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"[train] precision={precision}")
    dataset = SegmentDataset(
        feature_files,
        phone_ids,
        segment_frames=args.segment_frames,
        samples_per_file=args.samples_per_file,
    )
    sampler = None
    if args.balance_language_prefix:
        groups = [p.stem.split("_", 1)[0] for p in feature_files]
        counts = {group: groups.count(group) for group in set(groups)}
        weights = [1.0 / counts[group] for group in groups for _ in range(args.samples_per_file)]
        sampler = WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True)
        print(f"[train] balanced language groups={counts}", flush=True)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        persistent_workers=args.num_workers > 0,
    )

    is_flow = args.model_type in ("flow", "flow-lite")
    use_lite = args.lite or args.model_type == "flow-lite"
    if is_flow:
        hidden_size = 128 if use_lite and args.hidden_size == 192 else args.hidden_size
        num_layers = 2 if use_lite and args.num_layers == 3 else args.num_layers
        denoiser_channels = 96 if use_lite and args.denoiser_channels == 192 else args.denoiser_channels
        denoiser_layers = 6 if use_lite and args.denoiser_layers == 12 else args.denoiser_layers
        dilation_cycle = 3 if use_lite else 4
        model = FlowAcousticModel(
            n_mels=N_MELS,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_phones=len(phone_ids),
            phone_embedding_size=args.phone_embedding_size,
            denoiser_channels=denoiser_channels,
            denoiser_layers=denoiser_layers,
            dilation_cycle=dilation_cycle,
            separable=use_lite,
        ).to(device)
        all_mels = np.concatenate([p["mel"] for p in dataset.cached_payloads], axis=0)
        mel_mean = all_mels.mean(axis=0).astype(np.float32)
        mel_std = np.maximum(all_mels.std(axis=0), 0.5).astype(np.float32)
        model.set_mel_stats(torch.from_numpy(mel_mean), torch.from_numpy(mel_std))
    else:
        model = F0AcousticModel(
            n_mels=N_MELS,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            num_phones=len(phone_ids),
            phone_embedding_size=args.phone_embedding_size,
        ).to(device)
    if args.init_from:
        checkpoint = torch.load(args.init_from, map_location="cpu", weights_only=True)
        state = checkpoint["model"]
        shared = phone_ids.keys() & checkpoint["phone_ids"].keys()
        if not shared - {"<sil>"}:
            raise ValueError("No shared phones in initialization checkpoint")
        for key in ("phone_embedding.weight", "phone_classifier.weight", "phone_classifier.bias"):
            dest = model.state_dict()[key].cpu().clone()
            for name in shared:
                dest[phone_ids[name]] = state[key][checkpoint["phone_ids"][name]]
            state[key] = dest
        model.load_state_dict(state)
        print(f"[train] initialized {len(shared)}/{len(phone_ids)} phones from {args.init_from}")
    elif is_flow:
        initialize_coarse(model, dataset, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), fused=use_cuda)
    if resume_checkpoint is not None:
        if resume_checkpoint["model_config"] != model.config():
            raise ValueError("Resume checkpoint model architecture differs from current arguments")
        model.load_state_dict(resume_checkpoint["model"])
        optimizer.load_state_dict(resume_checkpoint["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, torch.Tensor):
                    state[key] = value.to(device)
        start_epoch = int(resume_checkpoint["epoch"]) + 1
        print(f"[train] resuming at epoch {start_epoch}/{args.epochs}")

    param_count = sum(p.numel() for p in model.parameters())
    print(f"[train] model={args.model_type} params={param_count/1e6:.2f}M pairs={len(pairs)} phones={len(phone_ids)} device={device}")
    writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        log_path = args.log_dir / output_path.parent.name
        writer = SummaryWriter(log_dir=str(log_path))
        print(f"[train] TensorBoard logs: {log_path.resolve()}")
    global_step = 0
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        running_loss = torch.zeros((), device=device)
        progress = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}", unit="batch", leave=False, dynamic_ncols=True)
        for batch_index, (phone_ids_batch, features, weights, target) in enumerate(progress, 1):
            phone_ids_batch = phone_ids_batch.to(device, non_blocking=True).long()
            features = features.to(device, non_blocking=True).float()
            weights = weights.to(device, non_blocking=True).float()
            target = target.to(device, non_blocking=True).float()

            is_consonant = (weights > 1.0).unsqueeze(-1)  # [B, T, 1]
            # Keep weights broadcastable instead of materializing [B,T,128].
            high_band_weights = torch.where(is_consonant, 6.0, 1.0)
            weight_sum = weights.sum().clamp_min(1.0)
            def weighted_frame_loss(error):
                low = error[:, :, :80].sum(dim=-1)
                high = error[:, :, 80:].sum(dim=-1) * high_band_weights.squeeze(-1)
                return ((low + high) / target.shape[-1] * weights).sum() / weight_sum

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=precision != "fp32"):
                if is_flow:
                    v_pred, v_target, coarse_mel, phone_logits = model.forward_train(
                        phone_ids_batch, features, target
                    )
                    flow_ch_loss = functional.l1_loss(v_pred, v_target, reduction="none")
                    flow_loss = weighted_frame_loss(flow_ch_loss)

                    coarse_ch_loss = functional.l1_loss(coarse_mel, target, reduction="none")
                    coarse_mel_loss = weighted_frame_loss(coarse_ch_loss)
                    coarse_delta = coarse_mel[:, 1:] - coarse_mel[:, :-1]
                    target_delta = target[:, 1:] - target[:, :-1]
                    valid = weights > 0
                    adjacent = valid[:, 1:] & valid[:, :-1]
                    delta = functional.l1_loss(coarse_delta, target_delta, reduction="none").mean(-1)
                    delta_loss = (delta * adjacent).sum() / adjacent.sum().clamp_min(1)
                    phone_loss = functional.cross_entropy(
                        phone_logits.transpose(1, 2), phone_ids_batch.masked_fill(~valid, -100)
                    )
                    # The coarse head is also the inference starting point. Teach it
                    # the spectrum early so short runs are usable before the flow
                    # denoiser has fully converged, then return to the usual balance.
                    coarse_weight = 0.5 + 1.0 * max(0.0, 1.0 - (epoch - 1) / 30.0)
                    loss = flow_loss + coarse_weight * (coarse_mel_loss + 0.5 * delta_loss) + 0.3 * phone_loss
                else:
                    predicted, phone_logits = model(
                        phone_ids_batch, features, return_phone_logits=True
                    )
                    channel_loss = functional.l1_loss(predicted, target, reduction="none")  # [B, T, 128]
                    mel_loss = weighted_frame_loss(channel_loss)
                    predicted_delta = predicted[:, 1:] - predicted[:, :-1]
                    target_delta = target[:, 1:] - target[:, :-1]
                    delta_loss = functional.l1_loss(predicted_delta, target_delta)
                    predicted_acceleration = predicted_delta[:, 1:] - predicted_delta[:, :-1]
                    target_acceleration = target_delta[:, 1:] - target_delta[:, :-1]
                    acceleration_loss = functional.l1_loss(
                        predicted_acceleration, target_acceleration
                    )
                    phone_loss = functional.cross_entropy(
                        phone_logits.transpose(1, 2), phone_ids_batch
                    )
                    loss = mel_loss + 0.5 * delta_loss + 0.2 * acceleration_loss + 0.3 * phone_loss

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.detach()
            global_step += 1
            if writer is not None and (batch_index % 20 == 0 or batch_index == len(loader)):
                writer.add_scalar("loss/train_step", loss.detach().item(), global_step)
                writer.flush()

        epoch_loss = (running_loss / max(1, len(loader))).item()
        progress.close()
        if writer is not None:
            writer.add_scalar("loss/train", epoch_loss, epoch)
            writer.add_scalar("learning_rate", optimizer.param_groups[0]["lr"], epoch)
            writer.flush()
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"[train] epoch {epoch:03d}/{args.epochs} loss={epoch_loss:.5f}")
        if epoch % 10 == 0 or epoch == args.epochs:
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "model_config": model.config(),
                    "phone_ids": phone_ids,
                    "sample_rate": SAMPLE_RATE,
                    "hop_length": HOP_LENGTH,
                    "n_mels": N_MELS,
                    "epoch": epoch,
                    "loss": epoch_loss,
                    "singer": singer_dirs[0].name,
                },
                output_path,
            )

    metadata_path = output_path.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(
            {
                "checkpoint": str(output_path),
                "singer": singer_dirs[0].name,
                "pairs": len(pairs),
                "phones": len(phone_ids),
                "epochs": args.epochs,
                "model": model.config(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    if writer is not None:
        writer.close()
    print(f"[train] checkpoint saved to {output_path}")


if __name__ == "__main__":
    main()
