"""Lazy raw-input encoders and output renderers used in the paper."""

from __future__ import annotations

import gc
import importlib
import importlib.metadata
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from safetensors.torch import load_file
from torch import nn

MODEL_REPO = "Rolsouze/unlocking-glw-at-scale"
MODEL_REVISION = "90d3f6759acff9350f8cd5b3c582fd8be291295d"
FLOWBIND_REPO = "yeonwoo378/flowbind"
FLOWBIND_REVISION = "4bc6b7aa4662be0b08299d172c874ad6a11ee9e0"
TEXT_ENCODER = ("google/embeddinggemma-300m", "57c266a740f537b4dc058e1b0cda161fd15afa75")
TEXT_DECODER = ("google/gemma-3-1b-pt", "fcf18a2a879aab110ca39f8bffbccd5d49d8eb29")
IMAGE_DECODER = (
    "sd2-community/stable-diffusion-2-1-unclip-small",
    "c4fa2c555799f276765c4b293c8ff5672d388948",
)
AUDIO_DECODER = ("cvssp/audioldm-m-full", "af776f973dbb56a13f3713267131fc6dd972b405")


def _cached_snapshot(model: tuple[str, str]) -> str:
    return snapshot_download(model[0], revision=model[1], local_files_only=True)


@contextmanager
def _ignore_clip_position_ids():
    from transformers import CLIPTextModel, CLIPVisionModelWithProjection

    classes = (
        (CLIPTextModel, r"^text_model\.embeddings\.position_ids$"),
        (CLIPVisionModelWithProjection, r"^vision_model\.embeddings\.position_ids$"),
    )
    previous = [model._keys_to_ignore_on_load_unexpected for model, _ in classes]
    try:
        for model, pattern in classes:
            model._keys_to_ignore_on_load_unexpected = [
                *(model._keys_to_ignore_on_load_unexpected or []), pattern
            ]
        yield
    finally:
        for (model, _), patterns in zip(classes, previous, strict=True):
            model._keys_to_ignore_on_load_unexpected = patterns


def release_file(name: str) -> str:
    return hf_hub_download(
        MODEL_REPO, name, revision=MODEL_REVISION, local_files_only=True
    )


def upstream_file(name: str) -> str:
    return hf_hub_download(
        FLOWBIND_REPO, name, revision=FLOWBIND_REVISION, local_files_only=True
    )


class _PrefixProjector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(768, 1152), nn.Tanh(), nn.Linear(1152, 3456))
        self.ln = nn.LayerNorm(1152)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.ln(self.net(value).reshape(-1, 3, 1152))


def _safe_load(path: str) -> Any:
    """Load trusted, pinned upstream weights without enabling arbitrary pickle code."""
    safe = [getattr, np.core.multiarray.scalar, np.dtype]
    if hasattr(np, "dtypes"):
        safe.append(np.dtypes.Float64DType)
    with torch.serialization.safe_globals(safe):
        return torch.load(path, map_location="cpu", weights_only=True)


class Specialists:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        stats = load_file(release_file("image_text_audio/normalization.safetensors"))
        self.stats = {
            name: (stats[f"{name}.mean"].to(device), stats[f"{name}.std"].to(device))
            for name in ("text", "image", "audio")
        }
        self.encoders: dict[str, Any] = {}
        self.decoder_name: str | None = None
        self.decoder: Any = None

    def normalize(self, name: str, value: torch.Tensor) -> torch.Tensor:
        mean, std = self.stats[name]
        return (value.float() - mean) / std

    def denormalize(self, name: str, value: torch.Tensor) -> torch.Tensor:
        mean, std = self.stats[name]
        return value.float() * std + mean

    @torch.inference_mode()
    def encode(self, name: str, value: Any) -> torch.Tensor:
        loader = getattr(self, f"_load_{name}_encoder")
        if name not in self.encoders:
            self.encoders[name] = loader()
        feature = getattr(self, f"_encode_{name}")(self.encoders[name], value)
        if feature.shape != (1, 768):
            raise RuntimeError(
                f"{name} encoder returned {tuple(feature.shape)}, expected (1, 768)."
            )
        return self.normalize(name, feature)

    @torch.inference_mode()
    def decode(self, name: str, value: torch.Tensor, seed: int) -> Any:
        if self.decoder_name != name:
            self.decoder = None
            self.decoder_name = None
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self.decoder = getattr(self, f"_load_{name}_decoder")()
            self.decoder_name = name
        return getattr(self, f"_decode_{name}")(
            self.decoder, self.denormalize(name, value), seed
        )

    def _load_text_encoder(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(
            _cached_snapshot(TEXT_ENCODER),
            device=str(self.device),
            local_files_only=True,
            model_kwargs={"dtype": torch.bfloat16},
        ).eval()

    def _encode_text(self, model, value: str) -> torch.Tensor:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Text input must be a non-empty string.")
        return model.encode([value], convert_to_tensor=True, normalize_embeddings=False)

    def _clip_cache(self) -> str:
        root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        return str(root / "clip")

    def _load_image_encoder(self):
        import clip

        model, preprocess = clip.load(
            "ViT-L/14", device=self.device, jit=False, download_root=self._clip_cache()
        )
        return model.eval(), preprocess

    def _encode_image(self, encoder, value) -> torch.Tensor:
        model, preprocess = encoder
        image = Image.open(value) if isinstance(value, (str, Path)) else value
        if not isinstance(image, Image.Image):
            raise TypeError("Image input must be a PIL image or path.")
        return model.encode_image(preprocess(image.convert("RGB")).unsqueeze(0).to(self.device))

    def _load_audio_encoder(self):
        package = Path(importlib.metadata.distribution("laion-clap").locate_file("laion_clap"))
        sys.path.insert(0, str(package))
        try:
            htsat = importlib.import_module("clap_module.htsat")
            module = importlib.import_module("clap_module.model")
        finally:
            sys.path.remove(str(package))
        with (package / "clap_module/model_configs/HTSAT-base.json").open() as handle:
            config = json.load(handle)
        branch = htsat.create_htsat_model(
            module.CLAPAudioCfp(**config["audio_cfg"]), enable_fusion=False
        )
        projection = nn.Sequential(
            nn.Linear(config["embed_dim"], 512), nn.ReLU(), nn.Linear(512, 512)
        )
        state = _safe_load(upstream_file("clap.pt"))
        state = state.get("state_dict", state)
        state = {key.removeprefix("module."): val for key, val in state.items()}
        for child, prefix in ((branch, "audio_branch."), (projection, "audio_projection.")):
            child.load_state_dict(
                {
                    key.removeprefix(prefix): val
                    for key, val in state.items()
                    if key.startswith(prefix)
                }
            )
            child.to(self.device).eval()
        bridge = nn.Sequential(nn.Linear(512, 768), nn.ReLU(), nn.Linear(768, 768))
        state = _safe_load(upstream_file("lightweight_audio_ae.pth"))
        bridge.load_state_dict(
            {
                key.removeprefix("encoder."): val
                for key, val in state.items()
                if key.startswith("encoder.")
            }
        )
        return branch, projection, bridge.to(self.device).eval()

    def _encode_audio(self, encoder, value) -> torch.Tensor:
        import torchaudio

        if isinstance(value, (str, Path)):
            import soundfile as sf

            samples, rate = sf.read(str(value), dtype="float32", always_2d=True)
            samples = torch.from_numpy(samples.T)
        else:
            samples, rate = value
            samples = torch.as_tensor(samples)
            if samples.ndim == 1:
                samples = samples.unsqueeze(0)
        samples = samples.float().mean(dim=0)
        if rate != 48_000:
            samples = torchaudio.functional.resample(samples, rate, 48_000)
        samples = samples[:480_000]
        samples = torch.nn.functional.pad(samples, (0, 480_000 - samples.numel()))
        samples = samples.unsqueeze(0).to(self.device)
        branch, projection, bridge = encoder
        data = {
            "waveform": samples,
            "longer": torch.zeros((1, 1), dtype=torch.bool, device=self.device),
        }
        embedded = branch(data, mixup_lambda=None, device=self.device)["embedding"]
        return bridge(torch.nn.functional.normalize(projection(embedded), dim=-1))

    def _load_text_decoder(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        state = _safe_load(upstream_file("gemmae_3.pt"))
        projector = _PrefixProjector().to(self.device)
        projector.load_state_dict(state["prefix_proj"])
        snapshot = _cached_snapshot(TEXT_DECODER)
        model = AutoModelForCausalLM.from_pretrained(
            snapshot, dtype=torch.bfloat16,
            local_files_only=True, attn_implementation="eager"
        ).to(self.device)
        model.load_state_dict(state["model"])
        tokenizer = AutoTokenizer.from_pretrained(
            snapshot, local_files_only=True
        )
        return model.eval(), projector.eval(), tokenizer

    def _decode_text(self, decoder, value, seed: int) -> str:
        del seed
        model, projector, tokenizer = decoder
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
            prefix = projector(value.to(self.device))
            bos = torch.full((1, 1), tokenizer.bos_token_id, device=self.device)
            embeds = torch.cat(
                [prefix, model.get_input_embeddings()(bos).to(prefix.dtype)], dim=1
            )
            ids = model.generate(
                inputs_embeds=embeds,
                attention_mask=torch.ones((1, 4), device=self.device, dtype=torch.long),
                max_new_tokens=64,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )[0]
        return tokenizer.decode(ids, skip_special_tokens=True)

    def _load_image_decoder(self):
        from diffusers import DiffusionPipeline

        with _ignore_clip_position_ids():
            pipe = DiffusionPipeline.from_pretrained(
                _cached_snapshot(IMAGE_DECODER), torch_dtype=torch.float16,
                local_files_only=True,
            ).to(self.device)
        pipe.vae.enable_slicing()
        pipe.set_progress_bar_config(disable=True)
        return pipe

    def _decode_image(self, pipe, value, seed: int) -> Image.Image:
        generator = torch.Generator(device=self.device).manual_seed(seed)
        return pipe(
            prompt=[""], image_embeds=value.half(), num_inference_steps=20,
            generator=generator, output_type="pil",
        ).images[0]

    def _load_audio_decoder(self):
        from diffusers import AudioLDMPipeline

        pipe = AudioLDMPipeline.from_pretrained(
            _cached_snapshot(AUDIO_DECODER), torch_dtype=torch.float16,
            local_files_only=True,
        ).to(self.device)
        pipe.set_progress_bar_config(disable=True)
        bridge = nn.Sequential(nn.Linear(768, 768), nn.ReLU(), nn.Linear(768, 512))
        state = _safe_load(upstream_file("lightweight_audio_ae.pth"))
        bridge.load_state_dict(
            {
                key.removeprefix("decoder."): val
                for key, val in state.items()
                if key.startswith("decoder.")
            }
        )
        return pipe, bridge.to(self.device, dtype=torch.float16).eval()

    def _decode_audio(self, decoder, value, seed: int) -> tuple[np.ndarray, int]:
        pipe, bridge = decoder
        generator = torch.Generator(device=self.device).manual_seed(seed)
        audio = pipe(
            prompt_embeds=bridge(value.half()), num_inference_steps=20, generator=generator
        ).audios[0]
        return np.asarray(audio, dtype=np.float32), 16_000
