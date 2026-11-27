# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check how the Qwen offline CLIs resolve ``--output-dir`` and ``--output-wav``."""

import sys
import warnings
from importlib import import_module

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_MODELS = ["qwen2_5_omni", "qwen3_omni"]


def _parse(monkeypatch, model, *flags):
    example = import_module(f"examples.offline_inference.{model}.end2end")
    monkeypatch.setattr(sys, "argv", ["end2end.py", *flags])
    return example.parse_args()


@pytest.mark.parametrize("model", _MODELS)
def test_output_dir_is_accepted(monkeypatch, model):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        args = _parse(monkeypatch, model, "--output-dir", "out_dir")
    assert args.output_dir == "out_dir"


@pytest.mark.parametrize("model", _MODELS)
def test_default_output_dir_is_unchanged(monkeypatch, model):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        args = _parse(monkeypatch, model)
    assert args.output_dir == "output_audio"


@pytest.mark.parametrize("model", _MODELS)
def test_output_wav_still_works_with_warning(monkeypatch, model):
    with pytest.warns(FutureWarning, match="use --output-dir"):
        args = _parse(monkeypatch, model, "--output-wav", "legacy_dir")
    assert args.output_dir == "legacy_dir"


@pytest.mark.parametrize("model", _MODELS)
def test_output_dir_wins_over_output_wav(monkeypatch, model):
    with pytest.warns(FutureWarning, match="ignored"):
        args = _parse(monkeypatch, model, "--output-wav", "legacy_dir", "--output-dir", "out_dir")
    assert args.output_dir == "out_dir"
