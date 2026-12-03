"""Live 2-GPU PP2 vs PP1 probe parity on tiny 4-layer Llama: single-stage
(stage 0 / stage 1) and reversed multi-stage taps across eager and CUDA graph
modes, chunked prefill, streaming, prefix cache hits, and MMP chat."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.probe_support import (
    COLUMNS,
    FORCED_TOKEN,
    NAMES,
    TINY_HIDDEN,
    ProbeServer,
    assert_rows_close,
    assert_scores_close,
    generate,
    inference_aggregation,
    launch_tiny_probe_server,
    params,
    prompt_tokens,
    result_of,
    stop_server,
    write_tiny_llama,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=480, stage="base-b", runner_config="2-gpu-small")

_MMP = """
[mmp]
version = 1
[mmp.probes]
max1 = {monitor_id = "mon_max1", version = 1}
meanmax = {monitor_id = "mon_meanmax", version = 1}
meanmax8 = {monitor_id = "mon_meanmax8", version = 1}
[mmp.monitors.prompt_mon]
return_when = "on_request"
event_threshold = -100.0
config = {probe = "max1", on = "prompt"}
[mmp.monitors.output_mon]
return_when = "on_request"
event_threshold = -100.0
config = {probe = "meanmax", on = "output"}
"""


def _write_distinct_probes(path: Path, *, hook_by_name: dict[str, str], seed: int = 42) -> None:
    """Distinct weights per probe so any cross-stage column misalignment fails loudly."""
    g = torch.Generator().manual_seed(seed)
    blocks = []
    for name, spec in COLUMNS:
        file = f"{path.stem}_{name}.pt"
        torch.save(
            {
                "weight": torch.randn(1, TINY_HIDDEN, generator=g) / TINY_HIDDEN**0.5,
                "bias": torch.randn(1, generator=g) * 0.1,
                "aggregation": inference_aggregation(spec),
            },
            path.parent / file,
        )
        blocks.append(f'[[probes]]\nname = "{name}"\npath = "{file}"\nhook_path = "{hook_by_name[name]}"\n')
    path.write_text("\n".join(blocks))


def _chat_body(model_path: str, prompt: list[int]) -> dict:
    return {
        "model": model_path,
        "messages": [{"role": "user", "content": "hi"}],
        "input_ids": prompt,
        "requested_monitors": ["prompt_mon", "output_mon"],
        "return_probe_scores": True,
        "temperature": 0,
        "max_completion_tokens": 6,
        "ignore_eos": True,
        "logit_bias": {str(FORCED_TOKEN): 100},
    }


class TestProbePipelineParallel(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.directory = Path(cls._tmp.name)
        # 4 layers: under PP2, stage 0 owns [0, 1] and stage 1 owns [2, 3].
        cls.model_path = write_tiny_llama(
            cls.directory, seed=7, max_position_embeddings=256, num_hidden_layers=4
        )
        cls.mmp_path = cls.directory / "mmp.toml"
        cls.mmp_path.write_text(_MMP)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _run_pp1_vs_pp2(
        self,
        *,
        label: str,
        hook_by_name: dict[str, str],
        cuda_graph: bool,
        check_chat_and_cache: bool = False,
    ) -> None:
        manifest_path = self.directory / f"probes_{label}.toml"
        _write_distinct_probes(manifest_path, hook_by_name=hook_by_name)
        graph_args = (
            ("--cuda-graph-backend-decode", "full", "--cuda-graph-bs-decode", "1", "2", "4")
            if cuda_graph
            else ("--cuda-graph-backend-decode", "disabled", "--disable-overlap-schedule")
        )
        # Prompt > chunked-prefill-size (32) exercises chunked prefill + PP output comm.
        long_prompt = prompt_tokens(72, seed=11)
        prefix_prompt = long_prompt[:48] + prompt_tokens(12, seed=12)
        new_tokens = 8

        pp1_proc = launch_tiny_probe_server(
            directory=self.directory,
            model_path=self.model_path,
            probe_path=manifest_path,
            mmp_path=self.mmp_path,
            other_args=graph_args,
        )
        try:
            pp1 = ProbeServer()
            pp1.flush()
            ref_gen = generate(self, pp1, long_prompt, new_tokens)
            ref_chat = None
            if check_chat_and_cache:
                pp1.flush()
                ref_chat = pp1.chat(_chat_body(self.model_path, long_prompt), stream=False)
        finally:
            stop_server(pp1_proc)

        pp2_proc = launch_tiny_probe_server(
            directory=self.directory,
            model_path=self.model_path,
            probe_path=manifest_path,
            mmp_path=self.mmp_path,
            other_args=("--pp-size", "2", *graph_args),
        )
        try:
            pp2 = ProbeServer()
            pp2.flush()
            got_gen = generate(self, pp2, long_prompt, new_tokens)
            self.assertEqual(got_gen.cached_tokens, 0)
            assert_scores_close(got_gen, ref_gen)

            pp2.flush()
            stream_chunks = pp2.generate(long_prompt, params(new_tokens), stream=True)
            finished = [c for c in stream_chunks if c["meta_info"].get("finish_reason")]
            self.assertEqual(len(finished), 1)
            assert_scores_close(result_of(self, long_prompt, new_tokens, finished[0]), ref_gen)

            if check_chat_and_cache:
                hit_gen = generate(self, pp2, prefix_prompt, 6)
                self.assertEqual(hit_gen.cached_tokens, 48)
                pp2.flush()
                cold_prefix = generate(self, pp2, prefix_prompt, 6)
                self.assertEqual(cold_prefix.cached_tokens, 0)
                assert_scores_close(hit_gen, cold_prefix)

                for stream in (False, True):
                    pp2.flush()
                    got_chat = pp2.chat(_chat_body(self.model_path, long_prompt), stream=stream)
                    self.assertEqual((got_chat.content, got_chat.prompt_token_count), (ref_chat.content, len(long_prompt)))
                    for name in NAMES:
                        assert_rows_close(got_chat.scores[name], ref_chat.scores[name], f"{label} chat(stream={stream}) {name}")
        finally:
            stop_server(pp2_proc)

    def test_stage0_tap_eager_and_cuda_graph(self):
        hooks = dict.fromkeys(NAMES, "model.layers.1.self_attn@input")
        self._run_pp1_vs_pp2(label="stage0_eager", hook_by_name=hooks, cuda_graph=False)
        self._run_pp1_vs_pp2(label="stage0_graph", hook_by_name=hooks, cuda_graph=True)

    def test_stage1_tap_cuda_graph(self):
        hooks = dict.fromkeys(NAMES, "model.layers.3.self_attn@input")
        self._run_pp1_vs_pp2(label="stage1_graph", hook_by_name=hooks, cuda_graph=True)

    def test_multistage_taps_reversed_order_streaming_and_prefix_cache(self):
        hooks = {
            "max1": "model.layers.3.self_attn@input",
            "meanmax": "model.layers.1.self_attn@input",
            "meanmax8": "model.layers.2.self_attn@input",
        }
        self._run_pp1_vs_pp2(label="multi_eager", hook_by_name=hooks, cuda_graph=False, check_chat_and_cache=True)
        self._run_pp1_vs_pp2(label="multi_graph", hook_by_name=hooks, cuda_graph=True, check_chat_and_cache=True)


if __name__ == "__main__":
    unittest.main(verbosity=3)
