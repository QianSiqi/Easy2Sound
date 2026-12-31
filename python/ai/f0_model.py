import numpy as np
import torch
import torch.nn as nn

try:
    from .flow import WaveNetDenoiser, sample_ot_cfm
    from .runtime_utils import apply_f0_deviation
except ImportError:
    from flow import WaveNetDenoiser, sample_ot_cfm
    from runtime_utils import apply_f0_deviation


class F0Predictor(nn.Module):
    """Legacy deterministic BiGRU F0 deviation predictor."""

    def __init__(
        self,
        num_phones: int,
        phone_embedding_size: int = 64,
        hidden_size: int = 128,
        num_layers: int = 2,
    ):
        super().__init__()
        self.num_phones = num_phones
        self.phone_embedding_size = phone_embedding_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.phone_embedding = nn.Embedding(num_phones, phone_embedding_size)
        # Inputs: phone_embedding (64) + voiced (1) + relative_pos (2) = 67 channels
        self.input_projection = nn.Sequential(
            nn.Linear(phone_embedding_size + 3, hidden_size),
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
        # Output: predicted natural-log F0 deviation (1 channel)
        self.output_projection = nn.Linear(hidden_size * 2, 1)

    def forward(self, phone_ids: torch.Tensor, features: torch.Tensor):
        # phone_ids: [B, T], features: [B, T, 3] -> [voiced, rel_pos[0], rel_pos[1]]
        phone_vectors = self.phone_embedding(phone_ids)
        x = torch.cat([phone_vectors, features], dim=-1)
        x = self.input_projection(x)
        x, _ = self.encoder(x)
        pred_deviation = self.output_projection(x).squeeze(-1)  # [B, T]
        return pred_deviation

    def config(self) -> dict:
        return {
            "model_type": "deterministic",
            "num_phones": self.num_phones,
            "phone_embedding_size": self.phone_embedding_size,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
        }


class FlowF0Predictor(nn.Module):
    """Stochastic OT-CFM F0 deviation predictor generating natural vibrato and inflections."""

    def __init__(
        self,
        num_phones: int,
        phone_embedding_size: int = 64,
        hidden_size: int = 128,
        num_layers: int = 2,
        denoiser_channels: int = 96,
        denoiser_layers: int = 6,
        dilation_cycle: int = 3,
        separable: bool = False,
    ):
        super().__init__()
        self.num_phones = num_phones
        self.phone_embedding_size = phone_embedding_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.denoiser_channels = denoiser_channels
        self.denoiser_layers = denoiser_layers
        self.dilation_cycle = dilation_cycle
        self.separable = bool(separable)

        self.phone_embedding = nn.Embedding(num_phones, phone_embedding_size)
        self.input_projection = nn.Sequential(
            nn.Linear(phone_embedding_size + 3, hidden_size),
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
        self.coarse_projection = nn.Linear(hidden_size * 2, 1)
        self.denoiser = WaveNetDenoiser(
            in_channels=1,
            cond_channels=hidden_size * 2 + 1,
            residual_channels=denoiser_channels,
            num_layers=denoiser_layers,
            dilation_cycle=dilation_cycle,
            separable=self.separable,
        )

        self.register_buffer("dev_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("dev_std", torch.tensor(0.06, dtype=torch.float32))

    def set_dev_stats(self, mean: float, std: float) -> None:
        self.dev_mean.fill_(float(mean))
        self.dev_std.fill_(max(0.01, float(std)))

    def encode(self, phone_ids: torch.Tensor, features: torch.Tensor):
        phone_vectors = self.phone_embedding(phone_ids)
        x = torch.cat([phone_vectors, features], dim=-1)
        x = self.input_projection(x)
        cond, _ = self.encoder(x)
        coarse_dev = self.coarse_projection(cond).squeeze(-1)  # [B, T]
        return cond, coarse_dev

    def forward_train(
        self,
        phone_ids: torch.Tensor,
        features: torch.Tensor,
        target_deviation: torch.Tensor,
    ):
        """Compute OT-CFM velocity prediction, target velocity, and coarse deviation."""
        cond, coarse_dev = self.encode(phone_ids, features)
        clipped = torch.clamp(target_deviation, -0.35, 0.35)
        x1 = ((clipped - self.dev_mean) / self.dev_std).unsqueeze(-1)  # [B, T, 1]
        coarse_norm = ((coarse_dev.detach() - self.dev_mean) / self.dev_std).unsqueeze(-1)
        denoiser_cond = torch.cat([cond, coarse_norm], dim=-1)

        batch_size = x1.shape[0]
        x0 = torch.randn_like(x1)
        t = torch.rand((batch_size,), device=x1.device, dtype=x1.dtype)
        t_view = t[:, None, None]
        x_t = (1.0 - t_view) * x0 + t_view * x1
        v_target = x1 - x0
        v_pred = self.denoiser(x_t, t, denoiser_cond)
        return v_pred.squeeze(-1), v_target.squeeze(-1), coarse_dev, clipped

    @torch.inference_mode()
    def sample(
        self,
        phone_ids: torch.Tensor,
        features: torch.Tensor,
        steps: int = 4,
        temperature: float = 0.55,
        seed: int | None = None,
        t_start: float = 0.5,
        method: str = "euler",
    ) -> torch.Tensor:
        """Stochastically sample a natural-log F0 deviation curve [B, T]."""
        cond, coarse_dev = self.encode(phone_ids, features)
        coarse_norm = ((coarse_dev - self.dev_mean) / self.dev_std).unsqueeze(-1)
        denoiser_cond = torch.cat([cond, coarse_norm], dim=-1)
        x1 = sample_ot_cfm(
            self.denoiser,
            denoiser_cond,
            out_channels=1,
            steps=steps,
            temperature=temperature,
            seed=seed,
            init_x=coarse_norm,
            t_start=t_start,
            noise_smooth_kernel=7,
            method=method,
        )
        return x1.squeeze(-1) * self.dev_std + self.dev_mean

    def forward(
        self,
        phone_ids: torch.Tensor,
        features: torch.Tensor,
        steps: int = 4,
        temperature: float = 0.55,
        seed: int | None = None,
        t_start: float = 0.5,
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
            "num_phones": self.num_phones,
            "phone_embedding_size": self.phone_embedding_size,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "denoiser_channels": self.denoiser_channels,
            "denoiser_layers": self.denoiser_layers,
            "dilation_cycle": self.dilation_cycle,
            "separable": self.separable,
        }


def build_f0_model(config: dict) -> nn.Module:
    """Instantiate either FlowF0Predictor or legacy F0Predictor from checkpoint config."""
    cfg = dict(config)
    model_type = cfg.pop("model_type", "deterministic")
    if model_type == "flow":
        return FlowF0Predictor(**cfg)
    return F0Predictor(**cfg)
