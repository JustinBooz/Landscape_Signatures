"""Independent selected-attention indexing checks; no weights or inference."""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest
import torch

from graph_pipeline.attention_lane.layer_features import _selected_attention
from scripts.representation_catalog import layers


def test_selected_attention_keeps_layer_head_query_and_prefix_axes():
    # Only two coordinates are nonzero, permitting an independent scalar
    # reference without reproducing the implementation's indexing/matmul.
    queries = (-1, 0, 544)
    tower = SimpleNamespace(torch=torch, fp32_matmul=nullcontext, scale={})
    output = {"qk": {}}
    references = []
    keys = np.arange(1094, dtype=np.float32)
    for li, layer in enumerate((6, 12, 18, 24)):
        q = torch.zeros((1, 16, 1094, 64), dtype=torch.float32)
        k = torch.zeros_like(q)
        scale = .125 + li * .03125
        tower.scale[layer - 1] = scale
        target = np.empty((16, 3, 1094), np.float32)
        for head in range(16):
            key_a = (keys % 19 - 9) / 16
            key_b = (keys % 13 - 6) / 16 + head / 32
            k[0, head, :, 0] = torch.from_numpy(key_a)
            k[0, head, :, 1] = torch.from_numpy(key_b)
            for qi, patch_query in enumerate(queries):
                token_query = 0 if patch_query == -1 else patch_query + 5
                a, b = 1 + head / 16 + li / 8, (qi + 1) / 2
                q[0, head, token_query, 0] = a
                q[0, head, token_query, 1] = b
                logits = (a * key_a + b * key_b) * scale
                weights = np.exp(logits.astype(np.float64) - logits.max())
                target[head, qi] = weights / weights.sum()
        output["qk"][layer] = (q, k)
        references.append(target)
    observed = _selected_attention(tower, output, queries)
    assert observed.shape == (4, 16, 3, 1094)
    np.testing.assert_allclose(observed, np.stack(references), atol=2e-9, rtol=1e-5)


def test_historical_pixel_mismatch_stops_before_model_or_attention_read(tmp_path, monkeypatch):
    crop_dir = tmp_path / "crops"
    crop_dir.mkdir()
    Image.fromarray(np.zeros((518, 518, 3), np.uint8)).save(crop_dir / "57.png")
    catalog = SimpleNamespace(resolve=lambda **kwargs: {"pixel_sha256": "0" * 64})
    monkeypatch.setattr(layers, "Catalog", lambda path: catalog)
    monkeypatch.setattr(layers, "storage_check", lambda path: None)
    model = Mock(side_effect=AssertionError("a mismatched crop must not load a model"))
    attention = Mock(side_effect=AssertionError("a mismatched crop must not read attention"))
    monkeypatch.setattr(layers, "load_cpu_tower", model)
    monkeypatch.setattr(layers, "read_attention", attention)
    with pytest.raises(ValueError, match="historical crop mismatch"):
        layers.measure_rows(tmp_path / "catalog.sqlite", [57], crop_dir, tmp_path / "output")
    model.assert_not_called()
    attention.assert_not_called()
