#!/usr/bin/env python3
"""Export trained Easy2Sound acoustic and F0 models to ONNX for PyTorch-free CPU/GPU inference."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ai.f0_model import FlowF0Predictor, build_f0_model
from ai.model import FlowAcousticModel, build_acoustic_model


class _AcousticEncoderWrapper(nn.Module):
    def __init__(self, model: FlowAcousticModel):
        super().__init__()
        self.model = model

    def forward(self, phone_ids: torch.Tensor, features: torch.Tensor):
        cond, coarse_mel, _ = self.model.encode(phone_ids, features)
        coarse_norm = self.model.normalize_mel(coarse_mel)
        return cond, coarse_norm


class _AcousticDenoiserWrapper(nn.Module):
    def __init__(self, model: FlowAcousticModel):
        super().__init__()
        self.denoiser = model.denoiser

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor):
        return self.denoiser(x_t, t, cond)


class _F0EncoderWrapper(nn.Module):
    def __init__(self, model: FlowF0Predictor):
        super().__init__()
        self.model = model

    def forward(self, phone_ids: torch.Tensor, features: torch.Tensor):
        cond, coarse_dev = self.model.encode(phone_ids, features)
        coarse_norm = ((coarse_dev - self.model.dev_mean) / self.model.dev_std).unsqueeze(-1)
        return cond, coarse_norm


class _F0DenoiserWrapper(nn.Module):
    def __init__(self, model: FlowF0Predictor):
        super().__init__()
        self.denoiser = model.denoiser

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor):
        return self.denoiser(x_t, t, cond)


def _export_onnx(module: nn.Module, args: tuple, path: Path, input_names: list[str], output_names: list[str], dynamic_axes: dict) -> None:
    module.eval()
    torch.onnx.export(
        module,
        args,
        str(path),
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"[export] wrote {path.name} ({path.stat().st_size / 1024.0:.1f} KB)")


def export_singer_onnx(ckpt_dir: Path, quantize: bool = False) -> Path:
    acoustic_ckpt_path = ckpt_dir / "acoustic.pt"
    if not acoustic_ckpt_path.exists():
        raise FileNotFoundError(f"Acoustic checkpoint not found: {acoustic_ckpt_path}")

    out_dir = ckpt_dir / "onnx"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(acoustic_ckpt_path, map_location="cpu")
    acoustic = build_acoustic_model(ckpt["model_config"])
    acoustic.load_state_dict(ckpt["model"])
    acoustic.eval()

    sample_T = 32
    dummy_phones = torch.zeros((1, sample_T), dtype=torch.long)
    dummy_feats = torch.zeros((1, sample_T, 4), dtype=torch.float32)

    meta: dict = {
        "phone_ids": ckpt["phone_ids"],
        "sample_rate": int(ckpt.get("sample_rate", 44100)),
        "hop_length": int(ckpt.get("hop_length", 512)),
        "n_mels": int(ckpt.get("n_mels", 128)),
    }

    if isinstance(acoustic, FlowAcousticModel):
        meta["acoustic_type"] = "flow"
        meta["mel_mean"] = acoustic.mel_mean.view(-1).tolist()
        meta["mel_std"] = acoustic.mel_std.view(-1).tolist()

        enc = _AcousticEncoderWrapper(acoustic)
        _export_onnx(
            enc,
            (dummy_phones, dummy_feats),
            out_dir / "acoustic_encoder.onnx",
            ["phone_ids", "features"],
            ["cond", "coarse_norm"],
            {
                "phone_ids": {0: "B", 1: "T"},
                "features": {0: "B", 1: "T"},
                "cond": {0: "B", 1: "T"},
                "coarse_norm": {0: "B", 1: "T"},
            },
        )

        cond_dim = acoustic.hidden_size * 2 + acoustic.n_mels
        dummy_x = torch.zeros((1, sample_T, acoustic.n_mels), dtype=torch.float32)
        dummy_t = torch.zeros((1,), dtype=torch.float32)
        dummy_cond = torch.zeros((1, sample_T, cond_dim), dtype=torch.float32)

        den = _AcousticDenoiserWrapper(acoustic)
        _export_onnx(
            den,
            (dummy_x, dummy_t, dummy_cond),
            out_dir / "acoustic_denoiser.onnx",
            ["x_t", "t", "cond"],
            ["velocity"],
            {
                "x_t": {0: "B", 1: "T"},
                "t": {0: "B"},
                "cond": {0: "B", 1: "T"},
                "velocity": {0: "B", 1: "T"},
            },
        )
    else:
        meta["acoustic_type"] = "deterministic"
        _export_onnx(
            acoustic,
            (dummy_phones, dummy_feats),
            out_dir / "acoustic.onnx",
            ["phone_ids", "features"],
            ["mel"],
            {
                "phone_ids": {0: "B", 1: "T"},
                "features": {0: "B", 1: "T"},
                "mel": {0: "B", 1: "T"},
            },
        )

    f0_ckpt_path = ckpt_dir / "f0_predictor.pt"
    if f0_ckpt_path.exists():
        f0_ckpt = torch.load(f0_ckpt_path, map_location="cpu")
        f0_model = build_f0_model(f0_ckpt.get("config", {}))
        f0_model.load_state_dict(f0_ckpt["model_state_dict"])
        f0_model.eval()
        meta["f0_phone_ids"] = f0_ckpt.get("phone_ids", ckpt["phone_ids"])

        dummy_f0_feats = torch.zeros((1, sample_T, 3), dtype=torch.float32)
        if isinstance(f0_model, FlowF0Predictor):
            meta["f0_type"] = "flow"
            meta["f0_dev_mean"] = float(f0_model.dev_mean.item())
            meta["f0_dev_std"] = float(f0_model.dev_std.item())

            _export_onnx(
                _F0EncoderWrapper(f0_model),
                (dummy_phones, dummy_f0_feats),
                out_dir / "f0_encoder.onnx",
                ["phone_ids", "features"],
                ["cond", "coarse_norm"],
                {
                    "phone_ids": {0: "B", 1: "T"},
                    "features": {0: "B", 1: "T"},
                    "cond": {0: "B", 1: "T"},
                    "coarse_norm": {0: "B", 1: "T"},
                },
            )

            f0_cond_dim = f0_model.hidden_size * 2 + 1
            _export_onnx(
                _F0DenoiserWrapper(f0_model),
                (
                    torch.zeros((1, sample_T, 1), dtype=torch.float32),
                    torch.zeros((1,), dtype=torch.float32),
                    torch.zeros((1, sample_T, f0_cond_dim), dtype=torch.float32),
                ),
                out_dir / "f0_denoiser.onnx",
                ["x_t", "t", "cond"],
                ["velocity"],
                {
                    "x_t": {0: "B", 1: "T"},
                    "t": {0: "B"},
                    "cond": {0: "B", 1: "T"},
                    "velocity": {0: "B", 1: "T"},
                },
            )
        else:
            meta["f0_type"] = "deterministic"
            _export_onnx(
                f0_model,
                (dummy_phones, dummy_f0_feats),
                out_dir / "f0_predictor.onnx",
                ["phone_ids", "features"],
                ["deviation"],
                {
                    "phone_ids": {0: "B", 1: "T"},
                    "features": {0: "B", 1: "T"},
                    "deviation": {0: "B", 1: "T"},
                },
            )

    if quantize:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            for onnx_file in sorted(out_dir.glob("*.onnx")):
                if onnx_file.name.endswith(".int8.onnx"):
                    continue
                q_path = onnx_file.with_suffix(".int8.onnx")
                # Quantize MatMul/Gemm/RNN ops (avoid ConvInteger which lacks default x86 CPU kernel)
                quantize_dynamic(
                    str(onnx_file),
                    str(q_path),
                    weight_type=QuantType.QUInt8,
                    op_types_to_quantize=["MatMul", "Gemm"],
                )
                print(f"[quantize] wrote {q_path.name} ({q_path.stat().st_size / 1024.0:.1f} KB)")
        except Exception as exc:
            print(f"[quantize] skipped: {exc}")

    meta_path = out_dir / "model_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[export] metadata saved to {meta_path}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Easy2Sound singer checkpoints to ONNX")
    parser.add_argument("--singer", required=True, help="Singer name or checkpoint directory path")
    parser.add_argument("--quantize", action="store_true", help="Also generate INT8 dynamic quantized ONNX files")
    args = parser.parse_args()

    candidate = Path(args.singer)
    if not candidate.is_dir() or not (candidate / "acoustic.pt").exists():
        src_candidate = Path("src/checkpoints") / candidate.name
        py_candidate = Path(__file__).resolve().parent / "checkpoints" / candidate.name
        candidate = src_candidate if (src_candidate / "acoustic.pt").exists() else py_candidate
    export_singer_onnx(candidate.resolve(), quantize=args.quantize)


if __name__ == "__main__":
    main()
