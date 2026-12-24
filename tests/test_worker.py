"""CPU tests for the warm process, including real tensor and AV operations."""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from h3_api.worker import Engine

ROOT = Path(__file__).resolve().parents[1]


def test_adapter_budget_and_scope(tmp_path, monkeypatch):
    # The production adapter itself runs on CPU. Its optional CUDA imports need no GPU.
    for name in ("comfy", "comfy.ops", "comfy.ldm.minimax.model", "comfy_kitchen.backends", "w4a8_ops"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    spec = importlib.util.spec_from_file_location("adapter_for_test", ROOT / "runtime/src/lora_adapter.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    prefix = "diffusion_model.blocks.0.mlp.fc1"
    file = tmp_path / "weights.safetensors"
    save_file({prefix + ".alpha": torch.tensor(2.0),
               prefix + ".lora_A.weight": torch.ones(2, 4),
               prefix + ".lora_B.weight": torch.ones(6, 2)}, file)
    with safe_open(file, framework="pt", device="cpu") as tensors:
        cache = {"budget_bytes": 40, "bytes": 0, "hits": 0}
        stats = {"calls": Counter(), "weight_cache": cache}
        layer = torch.nn.Linear(4, 6)
        adapter = module.Adapter(tensors, prefix, layer, stats, None)
        device = torch.device("cpu")
        first = adapter.weights(device)
        assert adapter.weights(device)[0] is first[0]
        assert stats["calls"][prefix] == 2
        assert cache["bytes"] == 40 and cache["hits"] == 1
        # A second pair cannot fit, even though it shares the prefix.
        uncached = module.Adapter(tensors, prefix, layer, stats, None)
        assert torch.equal(first[1], uncached.weights(device)[1])
        assert uncached.cached is None and cache["bytes"] == 40


@pytest.mark.skipif(not all(shutil.which(cmd) for cmd in ("ffmpeg", "ffprobe")),
                    reason="FFmpeg is required for the real output muxer")
def test_engine_reuses_backbone_and_condition(tmp_path, monkeypatch):
    import backbone
    import render
    import stage_fast

    # Replace only model/CUDA operations. Run the normal stage path, PyAV codec,
    # FFmpeg muxer, cleanup, and duration/format checks on small constant tensors.
    monkeypatch.setattr(render, "verify_weights", lambda *args, **kwargs: None)
    for name in ("synchronize", "reset_peak_memory_stats", "max_memory_allocated"):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "cpu-test")
    management = MagicMock()
    management.args = SimpleNamespace(fp16_vae=True, fp32_vae=False)
    monkeypatch.setitem(sys.modules, "comfy", SimpleNamespace(model_management=management))

    encoder = MagicMock()
    encoder.encode.side_effect = lambda args, **kwargs: (args.request.parent / "condition.safetensors").touch()
    monkeypatch.setitem(sys.modules, "prepare_condition", encoder)
    net = torch.nn.Identity()
    model = SimpleNamespace(model=SimpleNamespace(diffusion_model=net))
    loader = MagicMock(return_value=model)
    monkeypatch.setattr(backbone, "load_backbone", loader)

    def sample(args, files, *, model):
        for _ in range(args.steps):
            model.model.diffusion_model(torch.zeros(1))
        save_file({key: torch.zeros(shape) for key, shape in args.geometry.shapes.items()},
                  args.out / "latents.safetensors")
        return {"latent_sha256": {}, "weight_cache": None}

    monkeypatch.setattr(stage_fast, "sample", sample)
    nodes = MagicMock()
    monkeypatch.setitem(sys.modules, "nodes", nodes)
    vae = nodes.VAELoader.return_value.load_vae
    vae.return_value = (SimpleNamespace(first_stage_model=SimpleNamespace(tile_size=256),
                                        decode=lambda x: torch.ones(1, 165333, 2),
                                        audio_sample_rate=32000, vae_dtype=torch.float16),)
    nodes.VAEDecode.return_value.decode.return_value = (torch.zeros(124, 32, 32, 3),)
    engine = Engine(tmp_path, tmp_path)
    settings = dict(variant="fl2va", strategy="fast", width=32, height=32, duration=5,
                    output_fps=24, example=None, audio=True, steps=4)
    events = []
    for i in range(3):
        out = tmp_path / str(i)
        out.mkdir()
        settings["audio"] = i == 0
        report = engine.render({"settings": settings, "request": {"seed": i // 2}, "out": str(out)},
                               events.append)
        assert report["backbone_reused"] == (i != 0)
        assert report["condition_reused"] == (i == 1)
        assert ("audio" in report["stages"]) == settings["audio"]
        assert not net._forward_hooks
        assert (out / "output.mp4").stat().st_size > 0
        assert not (out / "latents.safetensors").exists()
        json.dumps(report)
    assert [e["step"] for e in events if "step" in e] == [1, 2, 3, 4] * 3
    assert loader.call_count == 1 and encoder.encode.call_count == 2
