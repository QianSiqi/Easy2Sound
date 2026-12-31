"""F0-conditioned acoustic models (deterministic BiGRU and OT-CFM Flow Matching)."""

from __future__ import annotations

import torch
from torch import nn

try:
    from .flow import WaveNetDenoiser, sample_ot_cfm
except ImportError:
    from flow import WaveNetDenoiser, sample_ot_cfm


class F0AcousticModel(nn.Module):
    """Legacy deterministic BiGRU acoustic model (kept for backward compatibility)."""

    def __init__(
        self,
        n_mels: int = 80,
        hidden_size: int = 192,
        num_layers: int = 3,
        num_phones: int = 1,
        phone_embedding_size: int = 64,
    ):
        super().__init__()
        self.n_mels = n_mels
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_phones = num_phones
        self.phone_embedding_size = phone_embedding_size
        self.phone_embedding = nn.Embedding(num_phones, phone_embedding_size)
        self.input_projection = nn.Sequential(
            nn.Linear(phone_embedding_size + 4, hidden_size),
            nn.SiLU(),
            nn.LayerNorm(hidden_size),
        )
        self.encoder = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, n_mels),
        )
        self.phone_classifier = nn.Linear(hidden_size * 2, num_phones)

    def forward(
        self,
        phone_ids: torch.Tensor,
        features: torch.Tensor,
        return_phone_logits: bool = False,
    ):
        """Return predicted log-mel and optionally auxiliary phone logits."""
        phone_vectors = self.phone_embedding(phone_ids)
        encoded = self.input_projection(torch.cat([phone_vectors, features], dim=-1))
        encoded, _ = self.encoder(encoded)
        mel = self.output_projection(encoded)
        if return_phone_logits:
            return mel, self.phone_classifier(encoded)
        return mel

    def config(self) -> dict:
        return {
            "model_type": "deterministic",
            "n_mels": self.n_mels,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "num_phones": self.num_phones,
            "phone_embedding_size": self.phone_embedding_size,
        }


class FlowAcousticModel(nn.Module):
    """Stochastic OT-CFM (Flow Matching) acoustic model with BiGRU condition encoder."""

    def __init__(
        self,
        n_mels: int = 128,
        hidden_size: int = 192,
        num_layers: int = 3,
        num_phones: int = 1,
        phone_embedding_size: int = 64,
        denoiser_channels: int = 192,
        denoiser_layers: int = 12,
        dilation_cycle: int = 4,
        separable: bool = False,
    ):
        super().__init__()
        self.n_mels = n_mels
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_phones = num_phones
        self.phone_embedding_size = phone_embedding_size
        self.denoiser_channels = denoiser_channels
        self.denoiser_layers = denoiser_layers
        self.dilation_cycle = dilation_cycle
        self.separable = bool(separable)

        self.phone_embedding = nn.Embedding(num_phones, phone_embedding_size)
        self.input_projection = nn.Sequential(
            nn.Linear(phone_embedding_size + 4, hidden_size),
            nn.SiLU(),
            nn.LayerNorm(hidden_size),
        )
        self.encoder = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        # Auxiliary coarse mel head keeps the BiGRU encoder grounded on phone/F0 structure
        self.coarse_projection = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, n_mels),
        )
        self.phone_classifier = nn.Linear(hidden_size * 2, num_phones)

        self.denoiser = WaveNetDenoiser(
            in_channels=n_mels,
            cond_channels=hidden_size * 2 + n_mels,
            residual_channels=denoiser_channels,
            num_layers=denoiser_layers,
            dilation_cycle=dilation_cycle,
            separable=self.separable,
        )

        # Per-channel normalization statistics stored in checkpoint state_dict
        self.register_buffer("mel_mean", torch.full((1, 1, n_mels), -5.5))
        self.register_buffer("mel_std", torch.full((1, 1, n_mels), 2.5))

    def set_mel_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        mean_t = torch.as_tensor(mean, dtype=torch.float32, device=self.mel_mean.device).view(1, 1, self.n_mels)
        std_t = torch.as_tensor(std, dtype=torch.float32, device=self.mel_std.device).view(1, 1, self.n_mels).clamp_min(0.5)
        self.mel_mean.copy_(mean_t)
        self.mel_std.copy_(std_t)

    def normalize_mel(self, mel: torch.Tensor) -> torch.Tensor:
        return (mel - self.mel_mean) / self.mel_std

    def denormalize_mel(self, norm_mel: torch.Tensor) -> torch.Tensor:
        return norm_mel * self.mel_std + self.mel_mean

    def encode(self, phone_ids: torch.Tensor, features: torch.Tensor):
        phone_vectors = self.phone_embedding(phone_ids)
        encoded = self.input_projection(torch.cat([phone_vectors, features], dim=-1))
        encoded, _ = self.encoder(encoded)
        coarse_mel = self.coarse_projection(encoded)
        phone_logits = self.phone_classifier(encoded)
        return encoded, coarse_mel, phone_logits

    def forward_train(
        self,
        phone_ids: torch.Tensor,
        features: torch.Tensor,
        target_mel: torch.Tensor,
    ):
        """Compute OT-CFM velocity prediction, target velocity, coarse mel, and phone logits."""
        cond, coarse_mel, phone_logits = self.encode(phone_ids, features)
        x1 = self.normalize_mel(target_mel)
        coarse_norm = self.normalize_mel(coarse_mel.detach())
        denoiser_cond = torch.cat([cond, coarse_norm], dim=-1)

        batch_size = x1.shape[0]
        x0 = torch.randn_like(x1)
        t = torch.rand((batch_size,), device=x1.device, dtype=x1.dtype)
        t_view = t[:, None, None]
        x_t = (1.0 - t_view) * x0 + t_view * x1
        v_target = x1 - x0
        v_pred = self.denoiser(x_t, t, denoiser_cond)
        return v_pred, v_target, coarse_mel, phone_logits

    @torch.inference_mode()
    def sample(
        self,
        phone_ids: torch.Tensor,
        features: torch.Tensor,
        steps: int = 4,
        temperature: float = 0.45,
        seed: int | None = None,
        t_start: float = 0.6,
        method: str = "euler",
    ) -> torch.Tensor:
        """Stochastically sample a log-mel spectrogram via Shallow OT-CFM integration."""
        cond, coarse_mel, _ = self.encode(phone_ids, features)
        coarse_norm = self.normalize_mel(coarse_mel)
        denoiser_cond = torch.cat([cond, coarse_norm], dim=-1)
        x1 = sample_ot_cfm(
            self.denoiser,
            denoiser_cond,
            out_channels=self.n_mels,
            steps=steps,
            temperature=temperature,
            seed=seed,
            init_x=coarse_norm,
            t_start=t_start,
            noise_smooth_kernel=5,
            method=method,
        )
        return self.denormalize_mel(x1)

    def forward(
        self,
        phone_ids: torch.Tensor,
        features: torch.Tensor,
        steps: int = 4,
        temperature: float = 0.45,
        seed: int | None = None,
        t_start: float = 0.6,
        method: str = "euler",
    ) -> torch.Tensor:
        return self.sample(
            phone_ids,
            features,
            steps=steps,
            temperature=temperature,
            seed=seed,
            t_start=t_start,
            method=method,
        )

    def config(self) -> dict:
        return {
            "model_type": "flow",
            "n_mels": self.n_mels,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "num_phones": self.num_phones,
            "phone_embedding_size": self.phone_embedding_size,
            "denoiser_channels": self.denoiser_channels,
            "denoiser_layers": self.denoiser_layers,
            "dilation_cycle": self.dilation_cycle,
            "separable": self.separable,
        }


def build_acoustic_model(model_config: dict) -> nn.Module:
    """Instantiate either FlowAcousticModel or legacy F0AcousticModel from checkpoint config."""
    cfg = dict(model_config)
    model_type = cfg.pop("model_type", "deterministic")
    if model_type == "flow":
        return FlowAcousticModel(**cfg)
    return F0AcousticModel(**cfg)
