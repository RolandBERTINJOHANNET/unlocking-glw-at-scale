"""The paper's image-text-audio global latent workspace."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from shimmer.modules.domain import DomainModule
from shimmer.modules.gw_module import GWModule
from shimmer.modules.selection import SelectionBase
from torch import nn

SPECIALISTS = ("text", "image", "audio")
FEATURE_DIM = WORKSPACE_DIM = 768
HIDDEN_DIM = 2812


class _IdentitySpecialist(DomainModule):
    def __init__(self) -> None:
        super().__init__(FEATURE_DIM)

    def encode(self, value):
        return value

    def decode(self, value):
        return value

    def compute_loss(self, pred, target, raw_target):  # pragma: no cover - inference only
        raise NotImplementedError


class _ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.in_layers = nn.Sequential(
            nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, width)
        )
        self.out_layers = nn.Sequential(
            nn.LayerNorm(width), nn.SiLU(), nn.Dropout(dropout), nn.Linear(width, width)
        )
        nn.init.zeros_(self.out_layers[-1].weight)
        nn.init.zeros_(self.out_layers[-1].bias)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.out_layers(self.in_layers(value))


class _Interface(nn.Module):
    """Keep the training checkpoint's ``encoder.*`` state-dict namespace."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.input_proj = nn.Linear(FEATURE_DIM, HIDDEN_DIM)
        self.encoder.blocks = nn.Sequential(*[_ResidualBlock(HIDDEN_DIM) for _ in range(3)])
        self.encoder.out_proj = nn.Linear(HIDDEN_DIM, WORKSPACE_DIM)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = self.encoder.input_proj(value)
        value = self.encoder.blocks(value)
        return self.encoder.out_proj(value)


class EqualSelection(SelectionBase):
    """Give every supplied specialist the same inference weight."""

    def forward(
        self,
        domains: Mapping[str, torch.Tensor],
        encodings_pre_fusion: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        del encodings_pre_fusion
        if not domains:
            raise ValueError("At least one input specialist is required.")
        weight = 1.0 / len(domains)
        first = next(iter(domains.values()))
        return {
            name: torch.full((first.shape[0],), weight, device=first.device)
            for name in domains
        }


def build_model() -> GWModule:
    """Build the exact 310,904,952-parameter paper architecture."""
    domain_modules = {name: _IdentitySpecialist() for name in SPECIALISTS}
    return GWModule(
        domain_modules,
        WORKSPACE_DIM,
        {name: _Interface() for name in SPECIALISTS},
        {name: _Interface() for name in SPECIALISTS},
        torch.tanh,
    )

