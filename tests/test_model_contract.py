import torch
from shimmer.modules.domain import DomainModule
from shimmer.modules.gw_module import GWModule
from torch import nn

from glw_at_scale.model import EqualSelection, build_model


class IdentitySpecialist(DomainModule):
    def __init__(self, width):
        super().__init__(width)

    def encode(self, value):
        return value

    def decode(self, value):
        return value

    def compute_loss(self, pred, target, raw_target):
        raise NotImplementedError


def test_paper_architecture_contract():
    with torch.device("meta"):
        model = build_model()
    assert tuple(model.gw_encoders) == ("text", "image", "audio")
    assert tuple(model.gw_decoders) == ("text", "image", "audio")
    assert sum(parameter.numel() for parameter in model.parameters()) == 310_904_952
    assert {parameter.device.type for parameter in model.parameters()} == {"meta"}


def test_equal_fusion_and_overlapping_target():
    model = GWModule(
        {name: IdentitySpecialist(2) for name in ("a", "b")},
        2,
        {"a": nn.Identity(), "b": nn.Identity()},
        {"a": nn.Identity(), "b": nn.Identity()},
        torch.tanh,
    )
    selection = EqualSelection()
    one = model.encode_and_fuse({"a": torch.tensor([[2.0, -1.0]])}, selection)
    two = model.encode_and_fuse(
        {"a": torch.tensor([[2.0, -1.0]]), "b": torch.tensor([[0.0, 3.0]])},
        selection,
    )
    assert torch.equal(one, torch.tanh(torch.tensor([[2.0, -1.0]])))
    assert torch.equal(two, torch.tanh(torch.tensor([[1.0, 1.0]])))
    assert torch.equal(model.decode(two, domains=["a"])["a"], two)

