#!/usr/bin/env python3
"""Train SV-style lightweight Neural Source-Filter iSTFT Vocoder and export to ONNX."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai.vocoder_neural import HOP_LENGTH, N_MELS, SAMPLE_RATE, LiteNSFiSTFTNet
from util.wav2mel_numpy import _mel_filterbank


class STFTSubDiscriminator(nn.Module):
    """Lightweight 2D Conv discriminator on log-magnitude + phase-free STFT spectrogram."""

    def __init__(self, n_fft: int, hop: int, win_len: int):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.win_len = win_len
        self.register_buffer("window", torch.hann_window(win_len))
        self.convs = nn.ModuleList([
            nn.Sequential(nn.utils.weight_norm(nn.Conv2d(1, 16, (3, 7), stride=(1, 2), padding=(1, 3))), nn.LeakyReLU(0.2)),
            nn.Sequential(nn.utils.weight_norm(nn.Conv2d(16, 32, (3, 7), stride=(2, 2), padding=(1, 3))), nn.LeakyReLU(0.2)),
            nn.Sequential(nn.utils.weight_norm(nn.Conv2d(32, 64, (3, 5), stride=(2, 2), padding=(1, 2))), nn.LeakyReLU(0.2)),
            nn.Sequential(nn.utils.weight_norm(nn.Conv2d(64, 64, (3, 5), stride=(2, 2), padding=(1, 2))), nn.LeakyReLU(0.2)),
        ])
        self.conv_post = nn.utils.weight_norm(nn.Conv2d(64, 1, (3, 3), padding=(1, 1)))

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        spec = torch.stft(wav, self.n_fft, self.hop, self.win_len, window=self.window, return_complex=True)
        # [B, 1, T, F] log-magnitude
        x = torch.log(torch.abs(spec) + 1e-5).transpose(1, 2).unsqueeze(1)
        fmap = []
        for layer in self.convs:
            x = layer(x)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return x, fmap


class MultiResSTFTDiscriminator(nn.Module):
    """3-scale STFT discriminator that sharpens harmonics and eliminates spectral fog."""

    def __init__(self):
        super().__init__()
        self.discs = nn.ModuleList([
            STFTSubDiscriminator(512, 128, 512),
            STFTSubDiscriminator(1024, 256, 1024),
            STFTSubDiscriminator(2048, 512, 2048),
        ])

    def forward(self, wav: torch.Tensor) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        outs, fmaps = [], []
        for d in self.discs:
            o, fm = d(wav)
            outs.append(o)
            fmaps.append(fm)
        return outs, fmaps


class MultiResSTFTLoss(nn.Module):
    """Multi-resolution STFT spectral convergence + log-magnitude L1 loss + Mel L1 loss."""

    def __init__(self, device: torch.device):
        super().__init__()
        self.configs = [(512, 128, 512), (1024, 256, 1024), (2048, 512, 2048)]
        for idx, (_, _, win_len) in enumerate(self.configs):
            self.register_buffer(f"win_{idx}", torch.hann_window(win_len, device=device))
        mel_fb = _mel_filterbank(SAMPLE_RATE, 2048, n_mels=N_MELS, fmin=40.0, fmax=16000.0)
        self.register_buffer("mel_fb", torch.from_numpy(mel_fb).to(device))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = torch.zeros((), device=pred.device, dtype=pred.dtype)
        for idx, (n_fft, hop, win_len) in enumerate(self.configs):
            win = getattr(self, f"win_{idx}")
            p_mag = torch.abs(torch.stft(pred, n_fft, hop, win_len, window=win, return_complex=True)) + 1e-7
            t_mag = torch.abs(torch.stft(target, n_fft, hop, win_len, window=win, return_complex=True)) + 1e-7
            sc_loss = torch.norm(t_mag - p_mag, p="fro") / (torch.norm(t_mag, p="fro") + 1e-6)
            mag_loss = F.l1_loss(torch.log(p_mag), torch.log(t_mag))
            loss = loss + sc_loss + mag_loss
            if n_fft == 2048:
                p_mel = torch.log(torch.clamp(torch.matmul(self.mel_fb, p_mag), min=1e-7))
                t_mel = torch.log(torch.clamp(torch.matmul(self.mel_fb, t_mag), min=1e-7))
                loss = loss + 1.5 * F.l1_loss(p_mel, t_mel)
        return loss / len(self.configs)


class VocoderDataset(Dataset):
    def __init__(self, singer_dir: Path, feature_dir: Path, segment_frames: int = 64, samples_per_file: int = 8):
        self.segment_frames = segment_frames
        self.samples_per_file = samples_per_file
        self.items = []

        for npz_path in sorted(feature_dir.glob("*.npz")):
            wav_path = singer_dir / f"{npz_path.stem}.wav"
            if not wav_path.exists():
                continue
            wav, sr = sf.read(str(wav_path), dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != SAMPLE_RATE:
                continue
            data = np.load(npz_path)
            mel = data["mel"].astype(np.float32)
            feats = data["features"].astype(np.float32)
            log_f0 = feats[:, 0]
            voiced = feats[:, 1]
            f0 = np.where(voiced > 0.5, np.exp(log_f0), 0.0).astype(np.float32)

            max_frames = min(len(mel), len(f0), len(wav) // HOP_LENGTH)
            if max_frames < 16:
                continue
            self.items.append({
                "wav": wav[: max_frames * HOP_LENGTH],
                "mel": mel[:max_frames],
                "f0": f0[:max_frames],
                "voiced": voiced[:max_frames],
            })
        print(f"[vocoder dataset] cached {len(self.items)} pairs in RAM")

    def __len__(self) -> int:
        return len(self.items) * self.samples_per_file

    def __getitem__(self, idx: int):
        item = self.items[idx // self.samples_per_file]
        T = len(item["mel"])
        seg = self.segment_frames
        if T <= seg:
            pad_f = seg - T
            mel = np.pad(item["mel"], ((0, pad_f), (0, 0)), constant_values=-11.5)
            f0 = np.pad(item["f0"], (0, pad_f))
            voiced = np.pad(item["voiced"], (0, pad_f))
            wav = np.pad(item["wav"], (0, pad_f * HOP_LENGTH))
        else:
            start = random.randint(0, T - seg)
            mel = item["mel"][start : start + seg]
            f0 = item["f0"][start : start + seg]
            voiced = item["voiced"][start : start + seg]
            s_idx = start * HOP_LENGTH
            wav = item["wav"][s_idx : s_idx + seg * HOP_LENGTH]
        return (
            torch.from_numpy(mel),
            torch.from_numpy(f0),
            torch.from_numpy(voiced),
            torch.from_numpy(wav),
        )


def export_vocoder_onnx(model: LiteNSFiSTFTNet, out_path: Path) -> None:
    model.eval()
    gen = model.generator.cpu()
    T = 32
    dummy_mel = torch.zeros((1, N_MELS, T), dtype=torch.float32)
    dummy_source = torch.zeros((1, 1, T * HOP_LENGTH), dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        gen,
        (dummy_mel, dummy_source),
        str(out_path),
        input_names=["mel", "source"],
        output_names=["mag", "cos_p", "sin_p"],
        dynamic_axes={
            "mel": {0: "B", 2: "T"},
            "source": {0: "B", 2: "N"},
            "mag": {0: "B", 2: "T_istft"},
            "cos_p": {0: "B", 2: "T_istft"},
            "sin_p": {0: "B", 2: "T_istft"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"[export] wrote {out_path} ({out_path.stat().st_size / 1024.0:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train lightweight Neural Source-Filter iSTFT Vocoder")
    parser.add_argument("--singer", required=True)
    parser.add_argument("--ckpt-dir", required=True)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--gan-warmup", type=int, default=15, help="Epochs of STFT pretraining before enabling GAN")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    singer_dir = Path(args.singer).resolve()
    ckpt_dir = Path(args.ckpt_dir).resolve()
    device_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(device_str)

    dataset = VocoderDataset(singer_dir, ckpt_dir / "features", segment_frames=64, samples_per_file=8)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, pin_memory=device.type == "cuda")

    model = LiteNSFiSTFTNet(initial_channel=args.dim).to(device)
    disc = MultiResSTFTDiscriminator().to(device)
    criterion = MultiResSTFTLoss(device).to(device)
    opt_g = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.5, betas=(0.8, 0.99))
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.epochs, eta_min=5e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.epochs, eta_min=2e-5)

    params = sum(p.numel() for p in model.parameters())
    print(f"[train vocoder] LiteNSFiSTFTNet params={params/1e6:.2f}M + MRD GAN device={device} epochs={args.epochs}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        disc.train()
        total_g = 0.0
        total_d = 0.0
        use_gan = epoch > args.gan_warmup
        for mel, f0, voiced, wav in loader:
            mel = mel.to(device, non_blocking=True)
            f0 = f0.to(device, non_blocking=True)
            voiced = voiced.to(device, non_blocking=True)
            wav = wav.to(device, non_blocking=True)

            pred_wav = model(mel, f0, voiced)

            if use_gan:
                d_real, _ = disc(wav)
                d_fake, _ = disc(pred_wav.detach())
                loss_d = sum(
                    torch.mean((1.0 - r) ** 2) + torch.mean(f ** 2)
                    for r, f in zip(d_real, d_fake)
                )
                opt_d.zero_grad(set_to_none=True)
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
                opt_d.step()
                total_d += float(loss_d.detach())

            stft_loss = criterion(pred_wav, wav) + 0.5 * F.l1_loss(pred_wav, wav)
            if use_gan:
                d_real_g, fmap_r = disc(wav)
                d_fake_g, fmap_f = disc(pred_wav)
                adv_loss = sum(torch.mean((1.0 - f) ** 2) for f in d_fake_g) / len(d_fake_g)
                fm_loss = sum(
                    F.l1_loss(ff, fr.detach())
                    for r_list, f_list in zip(fmap_r, fmap_f)
                    for fr, ff in zip(r_list, f_list)
                ) / (len(fmap_r) * len(fmap_r[0]))
                loss_g = stft_loss + 0.3 * adv_loss + 1.5 * fm_loss
            else:
                loss_g = stft_loss

            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt_g.step()
            total_g += float(loss_g.detach())

        sched_g.step()
        if use_gan:
            sched_d.step()
        avg_g = total_g / max(1, len(loader))
        avg_d = total_d / max(1, len(loader))
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"[train vocoder] epoch {epoch:03d}/{args.epochs} g_loss={avg_g:.4f} d_loss={avg_d:.4f}")

    pt_path = ckpt_dir / "vocoder_istft.pt"
    torch.save({"model": model.state_dict(), "dim": args.dim}, pt_path)
    export_vocoder_onnx(model, ckpt_dir / "onnx" / "vocoder_istft.onnx")


if __name__ == "__main__":
    main()
