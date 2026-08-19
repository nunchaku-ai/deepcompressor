# -*- coding: utf-8 -*-
"""Releasing the components a quantize-only run will never touch."""

import types

import torch.nn as nn

from deepcompressor.app.diffusion.ptq import release_unused_pipeline_components


class _Pipeline:
    def __init__(self):
        self.transformer = nn.Linear(4, 4)
        self.text_encoder = nn.Linear(4, 4)
        self.vae = nn.Linear(4, 4)
        self.scheduler = object()  # not a module, must survive untouched

    @property
    def components(self):
        return {
            "transformer": self.transformer,
            "text_encoder": self.text_encoder,
            "vae": self.vae,
            "scheduler": self.scheduler,
        }


def _config(skip_gen=True, skip_eval=True, lora=None, text=None):
    return types.SimpleNamespace(
        skip_gen=skip_gen,
        skip_eval=skip_eval,
        pipeline=types.SimpleNamespace(lora=lora),
        text=text,
    )


def test_releases_everything_but_the_denoiser():
    pipeline = _Pipeline()
    released = release_unused_pipeline_components(pipeline, _config())
    assert sorted(released) == ["text_encoder", "vae"]
    assert pipeline.text_encoder is None and pipeline.vae is None
    assert isinstance(pipeline.transformer, nn.Module), "the denoiser is the point of the run"
    assert pipeline.scheduler is not None, "a non-module component is not ours to drop"


def test_keeps_everything_when_the_run_generates():
    for kwargs in ({"skip_gen": False}, {"skip_eval": False}, {"skip_gen": False, "skip_eval": False}):
        pipeline = _Pipeline()
        assert release_unused_pipeline_components(pipeline, _config(**kwargs)) == []
        assert pipeline.text_encoder is not None and pipeline.vae is not None


def test_keeps_everything_when_another_pass_claims_the_pipeline():
    pipeline = _Pipeline()
    assert release_unused_pipeline_components(pipeline, _config(lora=object())) == []
    assert pipeline.text_encoder is not None

    pipeline = _Pipeline()
    text = types.SimpleNamespace(is_enabled=lambda: True)
    assert release_unused_pipeline_components(pipeline, _config(text=text)) == []
    assert pipeline.text_encoder is not None, "text-encoder quantization needs the encoder"

    pipeline = _Pipeline()
    disabled = types.SimpleNamespace(is_enabled=lambda: False)
    assert sorted(release_unused_pipeline_components(pipeline, _config(text=disabled))) == ["text_encoder", "vae"]


def test_bare_module_pipeline_is_left_alone():
    model = nn.Linear(4, 4)
    assert release_unused_pipeline_components(model, _config()) == []
