# -*- coding: utf-8 -*-
"""The weight store's contract, exercised on a toy model.

The one failure mode worth being paranoid about is silent loss of a mutation: a writeback
that does not actually persist, or a restore that quietly reverts to stale bytes. Every
test here that mutates ends by reading the result back through a *fresh* store, because a
cached mapping can make a broken persistence path look fine.
"""

import os

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from deepcompressor.nn.weight_store import WeightStore


class Block(nn.Module):
    def __init__(self, width: int = 8) -> None:
        super().__init__()
        self.proj = nn.Linear(width, width, bias=True)
        self.norm = nn.LayerNorm(width)


class Model(nn.Module):
    def __init__(self, blocks: int = 3, width: int = 8) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(Block(width) for _ in range(blocks))
        self.head = nn.Linear(width, 2)


@pytest.fixture()
def checkpoint(tmp_path):
    torch.manual_seed(0)
    model = Model()
    path = tmp_path / "model.safetensors"
    save_file({name: tensor.contiguous() for name, tensor in model.state_dict().items()}, str(path))
    return model, str(path), str(tmp_path / "scratch")


def make_store(checkpoint):
    _model, path, scratch = checkpoint
    return WeightStore([path], scratch, stages=("smooth", "gptq"))


def test_attach_swaps_to_views_and_preserves_values(checkpoint):
    model, _path, _scratch = checkpoint
    reference = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    store = make_store(checkpoint)
    swapped, skipped = store.attach(model, verify=True)
    assert swapped == len(list(model.parameters()))
    assert skipped == []
    for name, parameter in model.named_parameters():
        assert store.is_view(parameter.data), name
        assert torch.equal(parameter.data, reference[name]), name


def test_attach_verify_refuses_a_changed_parameter(checkpoint):
    model, _path, _scratch = checkpoint
    with torch.no_grad():
        model.blocks[0].proj.weight += 1.0
    store = make_store(checkpoint)
    with pytest.raises(ValueError, match="differs from the loaded parameter"):
        store.attach(model, verify=True)


def test_attach_skips_mismatched_names(checkpoint):
    model, _path, _scratch = checkpoint
    model.extra = nn.Linear(4, 4)
    store = make_store(checkpoint)
    _swapped, skipped = store.attach(model)
    assert {name for name in skipped if name.startswith("extra.")} == {"extra.weight", "extra.bias"}


def test_writeback_persists_through_a_fresh_store(checkpoint):
    model, path, scratch = checkpoint
    store = make_store(checkpoint)
    store.attach(model)
    block = model.blocks[1]
    store.materialize(block)
    with torch.no_grad():
        block.proj.weight.mul_(2.0)
    mutated = block.proj.weight.data.clone()
    store.writeback(block, stage="smooth", layer="blocks.1")
    # A fresh store -- new process, in effect -- must resolve the tensor to the overlay.
    fresh = WeightStore([path], scratch, stages=("smooth", "gptq"))
    assert torch.equal(fresh.view("blocks.1.proj.weight"), mutated)
    # And the original checkpoint must be untouched.
    original = WeightStore([path], os.path.join(scratch, "unused"), stages=("smooth",))
    del original._index["blocks.1.proj.weight"]  # force checkpoint-only resolution below
    checkpoint_only = _read_from_checkpoint_only(path, "blocks.1.proj.weight")
    assert not torch.equal(checkpoint_only, mutated)


def _read_from_checkpoint_only(path, name):
    from safetensors.torch import load_file

    return load_file(path)[name]


def test_restore_after_writeback_keeps_the_mutation(checkpoint):
    model, _path, _scratch = checkpoint
    store = make_store(checkpoint)
    store.attach(model)
    block = model.blocks[0]
    store.materialize(block)
    with torch.no_grad():
        block.proj.bias.add_(5.0)
    mutated = block.proj.bias.data.clone()
    store.writeback(block, stage="smooth", layer="blocks.0")
    store.refresh()
    count = store.restore(block, prefix="blocks.0")
    assert count == len(list(block.parameters()))
    assert store.is_view(block.proj.bias.data)
    assert torch.equal(block.proj.bias.data, mutated)


def test_restore_without_writeback_reverts(checkpoint):
    model, _path, _scratch = checkpoint
    store = make_store(checkpoint)
    reference = model.blocks[2].proj.weight.data.clone()
    store.attach(model)
    block = model.blocks[2]
    store.materialize(block)
    with torch.no_grad():
        block.proj.weight.mul_(3.0)
    store.restore(block, prefix="blocks.2")
    assert torch.equal(block.proj.weight.data, reference)


def test_overlay_order_later_stage_shadows_earlier(checkpoint):
    model, path, scratch = checkpoint
    store = make_store(checkpoint)
    store.attach(model)
    block = model.blocks[0]
    store.materialize(block)
    with torch.no_grad():
        block.proj.weight.fill_(1.0)
    store.writeback(block, stage="smooth", layer="blocks.0")
    with torch.no_grad():
        block.proj.weight.fill_(2.0)
    store.writeback(block, stage="gptq", layer="blocks.0")
    fresh = WeightStore([path], scratch, stages=("smooth", "gptq"))
    assert fresh.view("blocks.0.proj.weight").unique().item() == 2.0
    fresh.drop_stage("gptq")
    assert fresh.view("blocks.0.proj.weight").unique().item() == 1.0


def test_refresh_picks_up_a_replaced_file(checkpoint):
    """A writeback renames a new file over the old one; a stale mapping must not survive."""
    model, path, scratch = checkpoint
    writer = make_store(checkpoint)
    writer.attach(model)
    block = model.blocks[1]
    writer.materialize(block)
    with torch.no_grad():
        block.proj.weight.fill_(7.0)
    writer.writeback(block, stage="smooth", layer="blocks.1")

    reader = WeightStore([path], scratch, stages=("smooth", "gptq"))
    assert reader.view("blocks.1.proj.weight").unique().item() == 7.0
    # The writer replaces the file -- same path, new inode, as another rank would.
    with torch.no_grad():
        block.proj.weight.fill_(9.0)
    writer.writeback(block, stage="smooth", layer="blocks.1")
    reader.refresh()
    assert reader.view("blocks.1.proj.weight").unique().item() == 9.0


def test_completed_layers_reports_progress(checkpoint):
    model, _path, _scratch = checkpoint
    store = make_store(checkpoint)
    store.attach(model)
    assert store.completed_layers("smooth") == set()
    store.writeback(model.blocks[0], stage="smooth", layer="blocks.0")
    store.writeback(model.blocks[2], stage="smooth", layer="blocks.2")
    assert store.completed_layers("smooth") == {"blocks.0", "blocks.2"}
    assert store.completed_layers("gptq") == set()


def test_device_round_trip_then_restore_is_exact(checkpoint):
    """Residency moves a block to the device and back; restore must give back views."""
    model, _path, _scratch = checkpoint
    store = make_store(checkpoint)
    reference = {name: tensor.clone() for name, tensor in model.blocks[0].state_dict().items()}
    store.attach(model)
    block = model.blocks[0]
    # Simulate the round trip without a GPU: force a private copy the way `.to` would.
    for parameter in block.parameters():
        parameter.data = parameter.data.clone()
    assert not any(store.is_view(p.data) for p in block.parameters())
    store.restore(block, prefix="blocks.0")
    for name, parameter in block.named_parameters():
        assert store.is_view(parameter.data)
        assert torch.equal(parameter.data, reference[name])
