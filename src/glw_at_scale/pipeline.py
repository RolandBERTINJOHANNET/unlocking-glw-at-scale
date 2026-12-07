"""One public interface from raw specialist inputs to rendered outputs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from safetensors.torch import load_model

from .model import SPECIALISTS, EqualSelection, build_model
from .specialists import Specialists, release_file


class Pipeline:
    def __init__(self, model, specialists: Specialists, device: torch.device) -> None:
        self.model = model
        self.specialists = specialists
        self.device = device
        self.selection = EqualSelection()

    @classmethod
    def from_pretrained(cls, device: str = "cuda") -> Pipeline:
        selected = torch.device(device)
        if selected.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. This release requires an NVIDIA GPU.")
        model = build_model()
        missing, unexpected = load_model(
            model, release_file("image_text_audio/model.safetensors"), strict=False
        )
        if missing or unexpected:
            raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
        model.to(selected).eval()
        return cls(model, Specialists(selected), selected)

    @torch.inference_mode()
    def translate(
        self,
        inputs: Mapping[str, Any],
        targets: Sequence[str],
        seed: int = 0,
    ) -> dict[str, Any]:
        if not inputs:
            raise ValueError("Provide at least one input specialist.")
        unknown = (set(inputs) | set(targets)) - set(SPECIALISTS)
        if unknown:
            raise ValueError(f"Unknown specialists: {sorted(unknown)}")
        if not targets:
            raise ValueError("Provide at least one target specialist.")
        latents = {
            name: self.specialists.encode(name, value).to(self.device)
            for name, value in inputs.items()
        }
        state = self.model.encode_and_fuse(latents, self.selection)
        features = self.model.decode(state, domains=targets)
        return {
            name: self.specialists.decode(name, features[name], int(seed))
            for name in targets
        }
