# SPDX-License-Identifier: Apache-2.0
"""GPU tap installation: tap projection inside forward, span-probe folding,
torch.compile + CUDA graph replay, and arbitrary hook-path resolution."""

import tempfile
import unittest
from pathlib import Path

import torch
from goodfire_inference import score_linear_probe
from torch import nn

from sglang.srt.layers.activation_tap import TapPoint
from sglang.srt.layers.probe_aggregation.runtime import ProbeAggregationManager
from sglang.srt.layers.probe_inference import (
    ProbeSettings,
    install_probe_inference,
    load_probe_manifest_metadata,
    mark_peer_probe_taps,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")

HIDDEN = 8


class _ModelWithTap(nn.Module):
    def __init__(self, site: str):
        super().__init__()
        self.tap = TapPoint(site=site, hidden_size=HIDDEN)

    def forward(self, x):
        self.tap.capture(x)
        return x


def _install(model, checkpoint: dict, hook_path: str, directory: str):
    root = Path(directory)
    torch.save(checkpoint, root / "probe.pt")
    manifest = root / "probes.toml"
    manifest.write_text(f'[[probes]]\nname = "hold"\npath = "probe.pt"\nhook_path = "{hook_path}"\n')
    return install_probe_inference(
        model=model,
        settings=ProbeSettings(manifest=str(manifest), mmp_config=None, max_forward_rows=32),
        device="cuda",
    )


def _span_checkpoint() -> dict:
    return {
        "weight": torch.randn(8, HIDDEN),
        "bias": torch.randn(8),
        "aggregation": {
            "type": "covariance",
            "readout": torch.randn(4, 4, 4),
            "bias": torch.randn(4),
            "positive": [1, 3],
            "span_patterns": {"opening": [1, 2, 3], "closing": [4, 2, 5]},
        },
    }


class TestTapProbeInstall(CustomTestCase):
    def setUp(self):
        torch.manual_seed(5)

    def test_span_probe_installs_projection_block_with_single_output(self):
        checkpoint = _span_checkpoint()
        model = _ModelWithTap("model.layers.3.self_attn@input")
        with tempfile.TemporaryDirectory() as tmp:
            pack = _install(model, checkpoint, "model.layers.3.self_attn@input", tmp)
        manager = ProbeAggregationManager(
            probe_set=pack.probe_set,
            pool_size=3,
            kv_token_capacity=32,
            req_to_token=torch.zeros((3, 32), device="cuda", dtype=torch.int32),
            device="cuda",
            page_size=1,
        )
        self.assertEqual((pack.sites[0].logits.shape[1], len(pack.identity.names), manager.slot_scores.n_outputs), (8, 1, 1))
        hidden = torch.randn(11, HIDDEN, device="cuda", dtype=torch.bfloat16)
        model(hidden)
        torch.testing.assert_close(
            pack.assemble(11),
            score_linear_probe(hidden, checkpoint["weight"].cuda(), checkpoint["bias"].cuda()),
        )

    def test_projection_replays_in_cuda_graph_and_compiles(self):
        checkpoint = _span_checkpoint()
        model = _ModelWithTap("model.layers.3.self_attn@input")
        with tempfile.TemporaryDirectory() as tmp:
            pack = _install(model, checkpoint, "model.layers.3.self_attn@input", tmp)
        hidden = torch.randn(5, HIDDEN, device="cuda", dtype=torch.bfloat16)
        compiled = torch.compile(model, fullgraph=True)
        compiled(hidden)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            compiled(hidden)
        hidden.normal_()
        graph.replay()
        torch.testing.assert_close(
            pack.assemble(5),
            score_linear_probe(hidden, checkpoint["weight"].cuda(), checkpoint["bias"].cuda()),
            atol=0, rtol=0,
        )

    def test_linear_probes_install_at_any_tap(self):
        for site, hook_path in (
            ("model.layers.3@output", "model.model.layers.3@output"),
            ("language_model.model.layers.3.mlp@input", "model.layers.3.mlp@input"),
        ):
            with self.subTest(site=site), tempfile.TemporaryDirectory() as tmp:
                weight, bias = torch.randn(2, HIDDEN), torch.randn(2)
                model = _ModelWithTap(site)
                pack = _install(
                    model, {"weight": weight, "bias": bias, "aggregation": {"type": "meanmax", "window": 4, "reset": "never"}},
                    hook_path, tmp,
                )
                hidden = torch.randn(5, HIDDEN, device="cuda", dtype=torch.bfloat16)
                model(hidden)
                torch.testing.assert_close(pack.assemble(5), score_linear_probe(hidden, weight.cuda(), bias.cuda()), atol=0, rtol=0)

    def test_peer_active_marks_taps_without_allocating_projection(self):
        model = _ModelWithTap("model.layers.32@output")
        self.assertFalse(model.tap.active)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.save(
                {"weight": torch.randn(1, HIDDEN), "bias": torch.randn(1), "aggregation": {"type": "meanmax", "window": 1, "reset": "never"}},
                root / "p.pt",
            )
            manifest = root / "probes.toml"
            manifest.write_text('[[probes]]\nname = "p"\npath = "p.pt"\nhook_path = "model.layers.32"\n')
            meta = load_probe_manifest_metadata(str(manifest))
        self.assertEqual(meta.hook_paths, ("model.layers.32",))
        mark_peer_probe_taps(model, meta.hook_paths)
        self.assertTrue(model.tap.active)
        self.assertIsNone(model.tap._projection)
        # Capturing on a peer-active tap is a no-op with zero GPU buffers
        hidden = torch.randn(4, HIDDEN, device="cuda", dtype=torch.bfloat16)
        out = model(hidden)
        self.assertIs(out, hidden)


if __name__ == "__main__":
    unittest.main(verbosity=3)
