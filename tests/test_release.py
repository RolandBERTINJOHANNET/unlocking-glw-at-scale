import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, load_model

from glw_at_scale.model import build_model


def release_dir() -> Path:
    value = os.environ.get("GLW_RELEASE_DIR")
    if not value:
        pytest.skip("set GLW_RELEASE_DIR to validate exported release assets")
    return Path(value)


@pytest.mark.release
def test_normalization_roundtrip():
    stats = load_file(release_dir() / "image_text_audio/normalization.safetensors")
    feature = torch.linspace(-2, 2, 768)
    for name in ("text", "image", "audio"):
        normalized = (feature - stats[f"{name}.mean"]) / stats[f"{name}.std"]
        restored = normalized * stats[f"{name}.std"] + stats[f"{name}.mean"]
        assert torch.allclose(restored, feature, atol=1e-6)


@pytest.mark.release
def test_checkpoint_loads_exactly():
    model = build_model()
    missing, unexpected = load_model(
        model, release_dir() / "image_text_audio/model.safetensors", strict=False
    )
    assert not missing
    assert not unexpected
