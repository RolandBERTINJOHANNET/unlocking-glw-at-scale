"""Download and validate every asset needed by the image-text-audio release."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import sys
from pathlib import Path


def _setup(yes: bool) -> None:
    if platform.system() != "Linux":
        raise RuntimeError("v0.1.0 supports Linux with an NVIDIA GPU only.")
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    from .specialists import (
        AUDIO_DECODER,
        FLOWBIND_REPO,
        FLOWBIND_REVISION,
        IMAGE_DECODER,
        MODEL_REPO,
        MODEL_REVISION,
        TEXT_DECODER,
        TEXT_ENCODER,
    )

    api = HfApi()
    try:
        api.whoami()
        for repo, revision in (TEXT_ENCODER, TEXT_DECODER):
            api.model_info(repo, revision=revision)
    except Exception as error:
        raise RuntimeError(
            "Hugging Face access is not ready. Accept the terms for both Google models, "
            "then run `uv run hf auth login` and retry."
        ) from error

    hf_cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    existing = hf_cache
    while not existing.exists():
        existing = existing.parent
    if shutil.disk_usage(existing).free < 30 * 1024**3:
        raise RuntimeError(
            f"Less than 30 GB is free near {hf_cache}. Set HF_HOME to a larger disk and retry."
        )
    if not yes:
        answer = input(f"Download up to 30 GB into {hf_cache} and the CLIP cache? [y/N] ")
        if answer.lower() not in {"y", "yes"}:
            print("Cancelled.")
            return

    snapshot_download(MODEL_REPO, revision=MODEL_REVISION)
    for repo, revision in (TEXT_ENCODER, TEXT_DECODER, IMAGE_DECODER, AUDIO_DECODER):
        snapshot_download(repo, revision=revision)
    for filename in ("gemmae_3.pt", "clap.pt", "lightweight_audio_ae.pth"):
        hf_hub_download(FLOWBIND_REPO, filename, revision=FLOWBIND_REVISION)

    from clip import clip

    clip_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "clip"
    clip._download(clip._MODELS["ViT-L/14"], str(clip_root))
    print("Setup complete. Runtime is now cache-only.")


def main() -> None:
    parser = argparse.ArgumentParser(prog="glw-at-scale")
    subcommands = parser.add_subparsers(dest="command", required=True)
    setup = subcommands.add_parser("setup", help="download and validate inference assets")
    setup.add_argument("--yes", action="store_true", help="skip the download confirmation")
    args = parser.parse_args()
    try:
        if args.command == "setup":
            _setup(args.yes)
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
