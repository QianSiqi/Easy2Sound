"""Checkpoint-backed and ONNX-backed phone + F0 conditioned inference for Easy2Sound."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ai.audio import HOP_LENGTH, N_MELS, SAMPLE_RATE, build_pitch_features
from ai.phones import phone_class
from ai.runtime_utils import apply_f0_deviation, sample_ot_cfm_numpy


SILENCE_TOKENS = {"", "sil", "sp", "pau", "SP"}


def _ort_session_options() -> ort.SessionOptions:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    workers = max(1, int(os.environ.get("E2S_WORKERS", str(min(4, max(1, (os.cpu_count() or 2) // 2))))))
    threads = max(1, (os.cpu_count() or 4) // max(1, workers))
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return opts


def _create_vocoder_session(use_gpu: bool = False, base_dir: Path | None = None):
    vocoder_kind = os.environ.get("E2S_VOCODER", "hifigan").strip().lower()
    if vocoder_kind in {"istft", "vocos"} and base_dir is not None:
        istft_onnx = Path(base_dir) / "onnx" / "vocoder_istft.onnx"
        if istft_onnx.exists():
            from ai.vocoder_neural import OnnxNSFiSTFTVocoder

            return OnnxNSFiSTFTVocoder(istft_onnx)

    if vocoder_kind in {"lite", "ddsp"}:
        from ai.vocoder_lite import LiteHarmonicVocoder

        return LiteHarmonicVocoder()

    model_path = Path(__file__).resolve().parents[2] / "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02" / "model.onnx"
    if not model_path.exists():
        raise FileNotFoundError(f"F0 vocoder not found: {model_path}")
    available = set(ort.get_available_providers())
    if use_gpu:
        preferred = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    else:
        preferred = ["CPUExecutionProvider"]
    providers = [p for p in preferred if p in available] or ["CPUExecutionProvider"]
    return ort.InferenceSession(str(model_path), sess_options=_ort_session_options(), providers=providers)


def _create_onnx_session(path: Path, providers: list[str]) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), sess_options=_ort_session_options(), providers=providers)


class _BaseNeuralRenderer:
    """Shared phoneme mapping, prototype blending, and vocoder synthesis."""

    def __init__(self, base_dir: Path, sample_rate: int, hop_length: int, n_mels: int):
        self.base_dir = base_dir
        self.sample_rate = int(sample_rate)
        self.hop_length = int(hop_length)
        self.n_mels = int(n_mels)
        if self.sample_rate != SAMPLE_RATE or self.hop_length != HOP_LENGTH or self.n_mels != N_MELS:
            raise ValueError(
                "Checkpoint uses an incompatible feature format "
                f"({self.sample_rate}Hz/{self.hop_length}hop/{self.n_mels}mel); "
                f"expected {SAMPLE_RATE}Hz/{HOP_LENGTH}hop/{N_MELS}mel"
            )

        self.phone_ids: dict[str, int] = {}
        self.silence_id: int = 0
        self.f0_phone_ids: dict[str, int] | None = None
        self.is_flow_acoustic = False
        self.is_flow_f0 = False

        self.flow_steps = int(os.environ.get("E2S_FLOW_STEPS", "4"))
        self.flow_temperature = float(os.environ.get("E2S_FLOW_TEMP", "0.45"))
        self.flow_t_start = float(os.environ.get("E2S_FLOW_T_START", "0.6"))
        self.flow_method = os.environ.get("E2S_FLOW_METHOD", "euler").strip().lower()
        self.f0_steps = int(os.environ.get("E2S_F0_STEPS", "4"))
        self.f0_temperature = float(os.environ.get("E2S_F0_TEMP", "0.55"))
        self.f0_t_start = float(os.environ.get("E2S_F0_T_START", "0.5"))
        self.f0_method = os.environ.get("E2S_F0_METHOD", "euler").strip().lower()
        seed_env = os.environ.get("E2S_SEED", "").strip()
        self.seed = int(seed_env) if seed_env else None

        self.phone_prototypes: dict[str, np.ndarray] = {}
        prototype_path = base_dir / "phone_prototypes.npz"
        if prototype_path.exists():
            with np.load(prototype_path) as prototype_data:
                self.phone_prototypes = {
                    phone: prototype_data[phone].astype(np.float32)
                    for phone in prototype_data.files
                }
        self.use_prototypes = False
        self.vocoder: ort.InferenceSession | None = None

    def _init_prototype_policy(self) -> None:
        proto_env = os.environ.get("E2S_USE_PROTOTYPES", "").strip().lower()
        if proto_env in {"1", "true", "yes"}:
            self.use_prototypes = True
        elif proto_env in {"0", "false", "no"}:
            self.use_prototypes = False
        else:
            self.use_prototypes = not self.is_flow_acoustic

    def phone_ids_for(self, phonemes: list[str]) -> np.ndarray:
        ids = []
        for phoneme in phonemes:
            token = str(phoneme).strip()
            if token.lower() in SILENCE_TOKENS:
                token = "<sil>"
            ids.append(self.phone_ids.get(token, self.silence_id))
        return np.asarray(ids, dtype=np.int64)

    def f0_phone_ids_for(self, phonemes: list[str]) -> np.ndarray:
        """Map phone labels through the F0 model's own saved vocabulary."""
        vocabulary = self.f0_phone_ids or self.phone_ids
        silence_id = int(vocabulary.get("<sil>", 0))
        ids = []
        for phoneme in phonemes:
            token = str(phoneme).strip()
            if token.lower() in SILENCE_TOKENS:
                token = "<sil>"
            ids.append(int(vocabulary.get(token, silence_id)))
        return np.asarray(ids, dtype=np.int64)

    @staticmethod
    def _resize_prototype(prototype: np.ndarray, frames: int) -> np.ndarray:
        if frames == len(prototype):
            return prototype
        source = np.arange(len(prototype), dtype=np.float32)
        target = np.linspace(0.0, len(prototype) - 1, frames, dtype=np.float32)
        return np.stack(
            [np.interp(target, source, prototype[:, band]) for band in range(prototype.shape[1])],
            axis=-1,
        ).astype(np.float32)

    @staticmethod
    def _smooth_boundaries(log_mel: np.ndarray, phonemes: list[str]) -> np.ndarray:
        result = log_mel.copy()
        n_frames = len(phonemes)
        protected_classes = {"stop", "fricative", "affricate"}

        for i in range(1, n_frames):
            if phonemes[i] != phonemes[i - 1]:
                left_phone = phonemes[i - 1]
                right_phone = phonemes[i]
                if phone_class(left_phone) in protected_classes or phone_class(right_phone) in protected_classes:
                    continue

                left_start = i - 1
                while left_start > 0 and phonemes[left_start - 1] == left_phone:
                    left_start -= 1
                right_end = i + 1
                while right_end < n_frames and phonemes[right_end] == right_phone:
                    right_end += 1
                if i - left_start < 5 or right_end - i < 5:
                    continue

                left_frame = result[i - 1, :80].copy()
                right_frame = result[i, :80].copy()
                result[i - 1, :80] = left_frame * 0.8 + right_frame * 0.2
                result[i, :80] = left_frame * 0.2 + right_frame * 0.8
        return result

    def _apply_phone_prototypes(self, log_mel: np.ndarray, phonemes: list[str]) -> np.ndarray:
        if not self.phone_prototypes:
            return log_mel
        strengths = {
            "stop": 0.85,
            "fricative": 0.85,
            "affricate": 0.85,
            "liquid": 0.60,
            "nasal": 0.60,
            "glide": 0.50,
            "syllabic_nasal": 0.55,
        }
        result = log_mel.copy()
        start = 0
        while start < len(phonemes):
            phone = phonemes[start]
            end = start + 1
            while end < len(phonemes) and phonemes[end] == phone:
                end += 1
            prototype = self.phone_prototypes.get(phone)
            p_class = phone_class(phone)
            strength = strengths.get(p_class, 0.0)
            if prototype is not None and strength > 0.0:
                segment_len = end - start
                resized = self._resize_prototype(prototype, segment_len)
                model_mean = np.mean(result[start:end])
                proto_mean = np.mean(resized)
                offset = model_mean - proto_mean
                shaped = resized + offset
                detail_limit = 4.0 if p_class in ("stop", "fricative", "affricate") else 2.0
                shaped = result[start:end] + np.clip(
                    shaped - result[start:end], -detail_limit, detail_limit
                )
                w = np.ones(segment_len, dtype=np.float32)
                taper_len = min(3, segment_len // 2)
                if segment_len > 4 and taper_len > 0:
                    for idx in range(taper_len):
                        t = idx / taper_len
                        factor = 0.5 * (1.0 - math.cos(math.pi * t))
                        w[idx] = factor
                        w[-1 - idx] = factor
                blend = (strength * w)[:, None]
                result[start:end, :] = result[start:end, :] * (1.0 - blend) + shaped * blend
            start = end
        return self._smooth_boundaries(result, phonemes)

    def _vocode(
        self,
        log_mel: np.ndarray,
        midi_curve: np.ndarray,
        voiced: np.ndarray,
        phonemes: list[str],
        normalize: bool = True,
    ) -> np.ndarray:
        if self.use_prototypes:
            log_mel = self._apply_phone_prototypes(log_mel, phonemes)

        mel = log_mel.astype(np.float32)[None, :, :]
        f0 = np.zeros(len(midi_curve), dtype=np.float32)
        active = voiced > 0
        f0[active] = 440.0 * np.power(2.0, (np.asarray(midi_curve)[active] - 69.0) / 12.0)
        waveform = self.vocoder.run(
            ["waveform"],
            {"mel": mel, "f0": f0[None, :]},
        )[0][0].astype(np.float32)

        if normalize:
            peak = float(np.max(np.abs(waveform))) if len(waveform) else 0.0
            if peak > 0.0:
                waveform = waveform / peak * 0.95
        return waveform.astype(np.float32)


class OnnxNeuralRenderer(_BaseNeuralRenderer):
    """PyTorch-free ONNX Runtime renderer for low-memory CPU synthesis."""

    def __init__(self, onnx_dir: str | Path, device: str = "cpu"):
        self.onnx_dir = Path(onnx_dir)
        meta_path = self.onnx_dir / "model_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"ONNX metadata not found: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        super().__init__(
            base_dir=self.onnx_dir.parent,
            sample_rate=meta.get("sample_rate", SAMPLE_RATE),
            hop_length=meta.get("hop_length", HOP_LENGTH),
            n_mels=meta.get("n_mels", N_MELS),
        )

        self.phone_ids = {str(k): int(v) for k, v in meta["phone_ids"].items()}
        self.silence_id = int(self.phone_ids.get("<sil>", 0))

        available = set(ort.get_available_providers())
        use_gpu = str(device).lower().startswith("cuda") and "CUDAExecutionProvider" in available
        providers = (
            ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
            if use_gpu
            else ["CPUExecutionProvider"]
        )
        providers = [p for p in providers if p in available] or ["CPUExecutionProvider"]

        prefer_int8 = os.environ.get("E2S_ONNX_INT8", "1").strip().lower() not in {"0", "false", "no"}

        def _pick(stem: str) -> Path:
            int8_path = self.onnx_dir / f"{stem}.int8.onnx"
            fp32_path = self.onnx_dir / f"{stem}.onnx"
            if prefer_int8 and int8_path.exists():
                return int8_path
            return fp32_path

        self.acoustic_type = meta.get("acoustic_type", "flow")
        self.is_flow_acoustic = self.acoustic_type == "flow"
        if self.is_flow_acoustic:
            self.mel_mean = np.asarray(meta["mel_mean"], dtype=np.float32).reshape(1, 1, self.n_mels)
            self.mel_std = np.asarray(meta["mel_std"], dtype=np.float32).reshape(1, 1, self.n_mels)
            self.acoustic_encoder = _create_onnx_session(_pick("acoustic_encoder"), providers)
            self.acoustic_denoiser = _create_onnx_session(_pick("acoustic_denoiser"), providers)
        else:
            self.acoustic_session = _create_onnx_session(_pick("acoustic"), providers)

        self.f0_type = meta.get("f0_type", "")
        self.has_f0_predictor = False
        if self.f0_type:
            self.f0_phone_ids = {str(k): int(v) for k, v in meta.get("f0_phone_ids", self.phone_ids).items()}
            self.is_flow_f0 = self.f0_type == "flow"
            if self.is_flow_f0 and (self.onnx_dir / "f0_encoder.onnx").exists():
                self.f0_dev_mean = float(meta.get("f0_dev_mean", 0.0))
                self.f0_dev_std = float(meta.get("f0_dev_std", 0.06))
                self.f0_encoder = _create_onnx_session(_pick("f0_encoder"), providers)
                self.f0_denoiser = _create_onnx_session(_pick("f0_denoiser"), providers)
                self.has_f0_predictor = True
            elif (self.onnx_dir / "f0_predictor.onnx").exists():
                self.f0_session = _create_onnx_session(_pick("f0_predictor"), providers)
                self.has_f0_predictor = True

        self._init_prototype_policy()
        self.vocoder = _create_vocoder_session(use_gpu=use_gpu, base_dir=self.base_dir)

    def render_f0(
        self,
        midi_curve: np.ndarray,
        phonemes: list[str],
        voiced: np.ndarray | None = None,
        phone_positions: np.ndarray | None = None,
        predict_pitch: bool = True,
        normalize: bool = True,
    ) -> np.ndarray:
        if len(midi_curve) != len(phonemes):
            raise ValueError("MIDI and phoneme frame counts must match")

        if voiced is None:
            voiced = np.ones(len(midi_curve), dtype=np.float32)
        voiced = np.asarray(voiced, dtype=np.float32)
        features = build_pitch_features(midi_curve, voiced)
        if phone_positions is None:
            phone_positions = np.zeros((len(features), 2), dtype=np.float32)
        phone_positions = np.asarray(phone_positions, dtype=np.float32)
        if phone_positions.shape != (len(features), 2):
            raise ValueError("Phone positions must have shape [frames, 2]")

        if self.has_f0_predictor and predict_pitch:
            f0_in_feats = np.stack([voiced, phone_positions[:, 0], phone_positions[:, 1]], axis=-1).astype(np.float32)
            f0_phone_ids = self.f0_phone_ids_for(phonemes)[None, :]
            if self.is_flow_f0:
                cond, coarse_norm = self.f0_encoder.run(
                    ["cond", "coarse_norm"],
                    {"phone_ids": f0_phone_ids, "features": f0_in_feats[None, :, :]},
                )
                denoiser_cond = np.concatenate([cond, coarse_norm], axis=-1).astype(np.float32)
                x1 = sample_ot_cfm_numpy(
                    lambda x, t, c: self.f0_denoiser.run(["velocity"], {"x_t": x, "t": t, "cond": c})[0],
                    denoiser_cond,
                    out_channels=1,
                    steps=self.f0_steps,
                    temperature=self.f0_temperature,
                    seed=self.seed,
                    init_x=coarse_norm,
                    t_start=self.f0_t_start,
                    noise_smooth_kernel=7,
                    method=self.f0_method,
                )
                pred_deviation = (x1[0, :, 0] * self.f0_dev_std + self.f0_dev_mean).astype(np.float32)
            else:
                pred_deviation = self.f0_session.run(
                    ["deviation"],
                    {"phone_ids": f0_phone_ids, "features": f0_in_feats[None, :, :]},
                )[0][0].astype(np.float32)

            if (voiced > 0).any():
                midi_curve = apply_f0_deviation(midi_curve, pred_deviation, voiced)
                features = build_pitch_features(midi_curve, voiced)

        full_features = np.concatenate([features, phone_positions], axis=-1).astype(np.float32)[None, :, :]
        phone_ids = self.phone_ids_for(phonemes)[None, :]

        if self.is_flow_acoustic:
            cond, coarse_norm = self.acoustic_encoder.run(
                ["cond", "coarse_norm"],
                {"phone_ids": phone_ids, "features": full_features},
            )
            denoiser_cond = np.concatenate([cond, coarse_norm], axis=-1).astype(np.float32)
            x1 = sample_ot_cfm_numpy(
                lambda x, t, c: self.acoustic_denoiser.run(["velocity"], {"x_t": x, "t": t, "cond": c})[0],
                denoiser_cond,
                out_channels=self.n_mels,
                steps=self.flow_steps,
                temperature=self.flow_temperature,
                seed=self.seed,
                init_x=coarse_norm,
                t_start=self.flow_t_start,
                noise_smooth_kernel=5,
                method=self.flow_method,
            )
            log_mel = (x1 * self.mel_std + self.mel_mean)[0].astype(np.float32)
        else:
            log_mel = self.acoustic_session.run(
                ["mel"],
                {"phone_ids": phone_ids, "features": full_features},
            )[0][0].astype(np.float32)

        return self._vocode(log_mel, midi_curve, voiced, phonemes, normalize=normalize)


class NeuralRenderer(_BaseNeuralRenderer):
    """PyTorch checkpoint renderer (supports both Flow Matching and deterministic BiGRU)."""

    def __init__(self, checkpoint_path: str | Path, device: str = "cpu"):
        import torch
        from ai.f0_model import FlowF0Predictor, build_f0_model
        from ai.model import FlowAcousticModel, build_acoustic_model

        self._torch = torch
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device)
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        phone_ids = checkpoint.get("phone_ids")
        if not phone_ids:
            raise ValueError("Checkpoint has no phone vocabulary; retrain with TextGrid data")

        super().__init__(
            base_dir=self.checkpoint_path.parent,
            sample_rate=checkpoint.get("sample_rate", SAMPLE_RATE),
            hop_length=checkpoint.get("hop_length", HOP_LENGTH),
            n_mels=checkpoint.get("n_mels", 0),
        )
        self.phone_ids = phone_ids
        self.silence_id = int(self.phone_ids.get("<sil>", 0))

        self.model = build_acoustic_model(checkpoint["model_config"]).to(self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()
        self.is_flow_acoustic = isinstance(self.model, FlowAcousticModel)
        self._init_prototype_policy()

        f0_ckpt_path = self.checkpoint_path.with_name("f0_predictor.pt")
        self.f0_predictor = None
        if f0_ckpt_path.exists():
            try:
                f0_checkpoint = torch.load(f0_ckpt_path, map_location=self.device)
                f0_config = f0_checkpoint.get("config", {})
                self.f0_predictor = build_f0_model(f0_config)
                self.f0_predictor.load_state_dict(f0_checkpoint["model_state_dict"])
                self.f0_predictor.to(self.device)
                self.f0_predictor.eval()
                self.is_flow_f0 = isinstance(self.f0_predictor, FlowF0Predictor)
                saved_phone_ids = f0_checkpoint.get("phone_ids")
                if saved_phone_ids:
                    self.f0_phone_ids = {
                        str(phone): int(phone_id)
                        for phone, phone_id in saved_phone_ids.items()
                    }
                else:
                    embedding_size = self.f0_predictor.phone_embedding.num_embeddings
                    if embedding_size != len(self.phone_ids):
                        raise ValueError(
                            "legacy F0 checkpoint has no phone vocabulary and "
                            "its embedding size does not match the acoustic vocabulary"
                        )
                    self.f0_phone_ids = self.phone_ids
                print(f"[ai] F0 Predictor loaded successfully from {f0_ckpt_path}")
            except Exception as e:
                self.f0_predictor = None
                self.f0_phone_ids = None
                print(f"[ai] Warning: Failed to load F0 predictor: {e}")

        self.vocoder = _create_vocoder_session(use_gpu=self.device.type == "cuda", base_dir=self.base_dir)

    def render_f0(
        self,
        midi_curve: np.ndarray,
        phonemes: list[str],
        voiced: np.ndarray | None = None,
        phone_positions: np.ndarray | None = None,
        predict_pitch: bool = True,
        normalize: bool = True,
    ) -> np.ndarray:
        torch = self._torch
        if len(midi_curve) != len(phonemes):
            raise ValueError("MIDI and phoneme frame counts must match")

        if voiced is None:
            voiced = np.ones(len(midi_curve), dtype=np.float32)
        voiced = np.asarray(voiced, dtype=np.float32)
        features = build_pitch_features(midi_curve, voiced)
        if phone_positions is None:
            phone_positions = np.zeros((len(features), 2), dtype=np.float32)
        phone_positions = np.asarray(phone_positions, dtype=np.float32)
        if phone_positions.shape != (len(features), 2):
            raise ValueError("Phone positions must have shape [frames, 2]")

        if self.f0_predictor is not None and predict_pitch:
            f0_in_feats = np.stack([voiced, phone_positions[:, 0], phone_positions[:, 1]], axis=-1)
            f0_phone_ids = self.f0_phone_ids_for(phonemes)
            f0_phone_tensor = torch.from_numpy(f0_phone_ids).unsqueeze(0).to(self.device).long()
            f0_feat_tensor = torch.from_numpy(f0_in_feats).unsqueeze(0).to(self.device).float()

            with torch.inference_mode():
                if self.is_flow_f0:
                    pred_deviation = (
                        self.f0_predictor.sample(
                            f0_phone_tensor,
                            f0_feat_tensor,
                            steps=self.f0_steps,
                            temperature=self.f0_temperature,
                            seed=self.seed,
                            t_start=self.f0_t_start,
                            method=self.f0_method,
                        )
                        .squeeze(0)
                        .cpu()
                        .numpy()
                    )
                else:
                    pred_deviation = self.f0_predictor(f0_phone_tensor, f0_feat_tensor).squeeze(0).cpu().numpy()

            active = voiced > 0
            if active.any():
                midi_curve = apply_f0_deviation(midi_curve, pred_deviation, voiced)
                features = build_pitch_features(midi_curve, voiced)

        features = np.concatenate([features, phone_positions], axis=-1)
        phone_ids = self.phone_ids_for(phonemes)
        feature_tensor = torch.from_numpy(features).unsqueeze(0).to(self.device)
        phone_tensor = torch.from_numpy(phone_ids).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            if self.is_flow_acoustic:
                log_mel = (
                    self.model.sample(
                        phone_tensor,
                        feature_tensor,
                        steps=self.flow_steps,
                        temperature=self.flow_temperature,
                        seed=self.seed,
                        t_start=self.flow_t_start,
                        method=self.flow_method,
                    )
                    .squeeze(0)
                    .cpu()
                    .numpy()
                )
            else:
                log_mel = self.model(phone_tensor, feature_tensor).squeeze(0).cpu().numpy()

        return self._vocode(log_mel, midi_curve, voiced, phonemes, normalize=normalize)


def load_neural_renderer(checkpoint_or_dir: str | Path, device: str = "cpu") -> _BaseNeuralRenderer:
    """Load ONNX renderer when available (zero PyTorch overhead), else fall back to PyTorch."""
    target = Path(checkpoint_or_dir)
    ckpt_dir = target if target.is_dir() else target.parent
    onnx_dir = ckpt_dir / "onnx"
    backend = os.environ.get("E2S_BACKEND", "auto").strip().lower()

    if backend != "torch" and (onnx_dir / "model_meta.json").exists():
        return OnnxNeuralRenderer(onnx_dir, device=device)

    ckpt_path = target if target.is_file() else ckpt_dir / "acoustic.pt"
    return NeuralRenderer(ckpt_path, device=device)
