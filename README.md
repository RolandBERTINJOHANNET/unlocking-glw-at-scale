# Unlocking Global Latent Workspaces at Scale

This is the official code and checkpoint release for *Unlocking Global Latent
Workspaces at Scale for Naturalistic Multimodal Datasets*, by Roland
BERTIN-JOHANNET and Rufin VanRullen.

> This repository is being assembled for the first public release. The API and
> assets may change until `v0.1.0` is tagged.

[SHIMMER](https://github.com/ruflab/shimmer) implements the Global Latent
Workspace. This repository adds only the paper's specialist interfaces,
checkpoint loading, raw-input backbones, renderers, and guided demo.

## Requirements

The first release supports Linux, Python 3.11, and NVIDIA GPUs with at least
24 GB VRAM. We recommend 32 GB system RAM and 30 GB free disk space. Setup does
not require a GPU.

The text models are gated. On Hugging Face, accept the terms for
[`google/embeddinggemma-300m`](https://huggingface.co/google/embeddinggemma-300m)
and [`google/gemma-3-1b-pt`](https://huggingface.co/google/gemma-3-1b-pt) first.
Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if needed,
then run these commands from the cloned repository:

```bash
uv sync --frozen
uv run hf auth login
uv run glw-at-scale setup
uv run jupyter lab notebooks/demo.ipynb
```

The setup checks access before downloading, asks once, resumes interrupted
downloads, and uses the standard Hugging Face and OpenAI CLIP caches. It is safe
to run again. Set `HF_HOME` or `XDG_CACHE_HOME` before setup if you want the
caches elsewhere.

## Python

```python
from glw_at_scale import Pipeline

pipeline = Pipeline.from_pretrained(device="cuda")
outputs = pipeline.translate(
    {"text": "A snowboarder is airborne above a mountain."},
    targets=["image", "audio"],
    seed=0,
)
outputs["image"].save("snowboarder.png")
samples, sample_rate = outputs["audio"]
```

Inputs are a string for text, a PIL image or path for image, and an audio path
or `(samples, sample_rate)` pair for audio. Outputs always form a dictionary:
text is a string, image is a PIL image, and audio is `(samples, sample_rate)`.
Multiple inputs are fused with equal weight. Inputs and targets may overlap.

## Included

`v0.1.0` provides end-to-end inference for the paper's image–text–audio GLW:
all six pairwise translations, multiple-input fusion, multiple outputs, the
exact paper checkpoint, and its normalization statistics. The paper's
five-specialist ImageNet checkpoint is archived in the model release, but its
raw-input backbones are not wired up in this version.

Training is intentionally absent until the precomputed backbone latents are
published. Raw-dataset reconstruction, benchmark reproduction, and later
research variants are also outside this release.

## Troubleshooting

- An access error during setup means one of the two Google model agreements has
  not been accepted by the logged-in Hugging Face account.
- A missing-file error at runtime means setup did not finish in the cache visible
  to the current process. Re-run setup with the same `HF_HOME`.
- CUDA out-of-memory errors usually mean another process occupies the GPU. The
  pipeline keeps only one large target renderer resident at a time.
- Runtime is deliberately cache-only. It never silently downloads a model.

## Citation

Citation metadata is in [`CITATION.cff`](CITATION.cff).

## Licenses

The code is MIT-licensed. The released GLW checkpoint and normalization tensors
are CC BY 4.0. Backbones, renderers, bridge weights, and demo inputs retain their
upstream terms; see [`THIRD_PARTY.md`](THIRD_PARTY.md).
