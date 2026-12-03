"""Live 2-GPU Prefill/Decode (PD) vs Unified probe parity on tiny 4-layer Llama:
/generate scores, /v1/chat/completions streaming & non-streaming MMP monitors
(on=prompt/output/both, repeat=once, read=end), HTTP score merge, chunked
prefill, and decode-side radix cache."""

from __future__ import annotations

import concurrent.futures
import json
import os
import random
import tempfile
import unittest
from pathlib import Path
from typing import Any

import requests

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.probe_support import (
    COLUMNS, FORCED_TOKEN, NAMES, TINY_HIDDEN, TINY_TAP, ProbeServer,
    assert_rows_close, generate, launch_tiny_probe_server, params,
    prompt_tokens, stop_server, write_probes, write_tiny_llama,
)
from sglang.test.test_utils import CustomTestCase, find_available_port

register_cuda_ci(est_time=360, stage="base-b", runner_config="2-gpu-small")

_MMP = """
[mmp]
version = 1
[mmp.probes]
max1 = {monitor_id = "mon_max1", version = 1}
meanmax = {monitor_id = "mon_meanmax", version = 1}
meanmax8 = {monitor_id = "mon_meanmax8", version = 1}
[mmp.monitors.prompt_only]
return_when = "on_request"
event_threshold = -100.0
config = {probe = "max1", on = "prompt"}
[mmp.monitors.both_once]
return_when = "on_request"
event_threshold = -100.0
config = {probe = "max1", on = "both", repeat = "once"}
[mmp.monitors.both_always]
return_when = "on_request"
event_threshold = -100.0
config = {probe = "meanmax", on = "both", repeat = "always"}
[mmp.monitors.out_end]
return_when = "on_request"
event_threshold = -100.0
config = {probe = "meanmax8", on = "output", read = "end"}
"""
_ALL_MONITORS = ["prompt_only", "both_once", "both_always", "out_end"]


def _detect_pd_backend() -> str:
    if env_backend := os.environ.get("SGLANG_TEST_PROBE_PD_BACKEND"):
        return env_backend
    for name in ("nixl", "mooncake"):
        try:
            __import__(name)
            return name
        except ImportError:
            pass
    return "nixl"


def _post_chat_raw(base_url: str, body: dict, *, stream: bool) -> dict[str, Any]:
    resp = requests.post(base_url + "/v1/chat/completions", json={**body, "stream": stream}, timeout=300, stream=stream)
    assert resp.status_code == 200, f"{base_url} -> {resp.status_code}: {resp.text}"
    if not stream:
        msg = resp.json()["choices"][0]["message"]
        return {"content": msg.get("content") or "", "monitoring": msg.get("monitoring") or {}}
    content, chunks = "", []
    for line in resp.iter_lines(decode_unicode=True):
        if line and line.startswith("data: ") and (p := line.removeprefix("data: ")) != "[DONE]":
            for c in json.loads(p).get("choices", []):
                delta = c.get("delta") or {}
                content += delta.get("content") or ""
                if "monitoring" in delta:
                    chunks.append(delta["monitoring"])
    return {"content": content, "chunks": chunks}


def _collect_stream_scores(chunks: list[dict[str, Any]]) -> dict[str, list[float | None]]:
    out: dict[str, list[float | None]] = {}
    for mon in chunks:
        for name, blk in (mon.get("scores") or {}).items():
            col = out.setdefault(name, [])
            s, v = blk["first_position"], blk["values"]
            col.extend([None] * max(0, s + len(v) - len(col)))
            col[s : s + len(v)] = v
    return out


class TestProbePDDisaggregation(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.directory = Path(cls._tmp.name)
        cls.model_path = write_tiny_llama(cls.directory, seed=13, max_position_embeddings=256, num_hidden_layers=4)
        cls.probe_path = cls.directory / "probes.toml"
        write_probes(cls.probe_path, d_model=TINY_HIDDEN, columns=COLUMNS, hook_path=TINY_TAP, seed=13)
        cls.mmp_path = cls.directory / "mmp.toml"
        cls.mmp_path.write_text(_MMP)
        cls.backend = _detect_pd_backend()

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _launch(self, url: str, gpu: str, *other_args: str):
        return launch_tiny_probe_server(
            directory=self.directory, model_path=self.model_path, probe_path=self.probe_path,
            mmp_path=self.mmp_path, base_url=url, env={"CUDA_VISIBLE_DEVICES": gpu}, other_args=other_args,
        )

    def _chat_body(self, prompt: list[int], new_tokens: int) -> dict:
        return {
            "model": self.model_path, "messages": [{"role": "user", "content": "hi"}],
            "input_ids": prompt, "requested_monitors": _ALL_MONITORS, "return_probe_scores": True,
            "temperature": 0, "max_completion_tokens": new_tokens, "ignore_eos": True,
            "logit_bias": {str(FORCED_TOKEN): 100},
        }

    def _pd_pair(self, p_url: str, d_url: str, b_port: int, endpoint: str, body: dict, *, stream: bool = False):
        pd = {"bootstrap_host": "127.0.0.1", "bootstrap_port": b_port, "bootstrap_room": random.randint(1, (1 << 62) - 1)}
        req = {**body, **pd}
        call = (
            (lambda u: ProbeServer(u).generate(req["input_ids"], req["sampling_params"], stream=stream, **pd))
            if endpoint == "/generate"
            else (lambda u: _post_chat_raw(u, req, stream=stream))
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fp, fd = pool.submit(call, p_url), pool.submit(call, d_url)
            return fp.result(timeout=300), fd.result(timeout=300)

    def _assert_gen_parity(self, p_res: dict, d_res: dict, ref: Any, tag: str) -> None:
        self.assertEqual(d_res["output_ids"], ref.output_ids)
        for name in NAMES:
            assert_rows_close(p_res["meta_info"]["prompt_probe_scores"][name], ref.prompt_scores[name], f"{tag} prompt {name}")
            assert_rows_close(d_res["meta_info"]["probe_scores"][name], ref.output_scores[name], f"{tag} output {name}")

    def test_pd_vs_unified_parity_mmp_and_decode_radix_cache(self):
        long_prompt = prompt_tokens(72, seed=21)  # > chunked_prefill_size (32)
        prefix_prompt = long_prompt[:48] + prompt_tokens(12, seed=22)
        new_tokens = 8

        u_url = f"http://127.0.0.1:{find_available_port(31000)}"
        u_proc = self._launch(u_url, "0")
        try:
            u_srv = ProbeServer(u_url)
            u_srv.flush(); ref_gen = generate(self, u_srv, long_prompt, new_tokens)
            u_srv.flush(); ref_prefix = generate(self, u_srv, prefix_prompt, 6)
            u_srv.flush(); ref_non = _post_chat_raw(u_url, self._chat_body(long_prompt, new_tokens), stream=False)
            u_srv.flush(); ref_str = _post_chat_raw(u_url, self._chat_body(long_prompt, new_tokens), stream=True)
        finally:
            stop_server(u_proc)

        p_url = f"http://127.0.0.1:{find_available_port(31100)}"
        d_url = f"http://127.0.0.1:{find_available_port(31200)}"
        b_port = find_available_port(31300)
        p_proc = self._launch(p_url, "0", "--disaggregation-mode", "prefill", "--disaggregation-bootstrap-port", str(b_port), "--disaggregation-transfer-backend", self.backend)
        d_proc = None
        try:
            d_proc = self._launch(d_url, "1", "--disaggregation-mode", "decode", "--disaggregation-decode-enable-radix-cache", "--disaggregation-transfer-backend", self.backend)

            # 1. /generate + decode-side radix prefix cache hit parity.
            self._assert_gen_parity(*self._pd_pair(p_url, d_url, b_port, "/generate", {"input_ids": long_prompt, "sampling_params": params(new_tokens)}), ref_gen, "PD /generate")
            self._assert_gen_parity(*self._pd_pair(p_url, d_url, b_port, "/generate", {"input_ids": prefix_prompt, "sampling_params": params(6)}), ref_prefix, "PD prefix-hit")

            # 2. Non-streaming /v1/chat/completions MMP + return_probe_scores=True merge.
            p_non, d_non = self._pd_pair(p_url, d_url, b_port, "/v1/chat/completions", self._chat_body(long_prompt, new_tokens), stream=False)
            self.assertEqual(d_non["content"], ref_non["content"])
            p_mon, d_mon, ref_mon = p_non["monitoring"], d_non["monitoring"], ref_non["monitoring"]
            self.assertEqual((d_mon["prompt_token_count"], d_mon["probes"]), (len(long_prompt), ref_mon["probes"]))
            self.assertEqual(set(d_mon["events"]), set(ref_mon["events"]))
            for k in ref_mon["events"]:
                self.assertAlmostEqual(d_mon["events"][k], ref_mon["events"][k], places=2)
            for name in NAMES:
                self.assertEqual((p_mon["scores"][name]["first_position"], len(p_mon["scores"][name]["values"]), d_mon["scores"][name]["first_position"]), (0, len(long_prompt), len(long_prompt)))
                assert_rows_close(p_mon["scores"][name]["values"] + d_mon["scores"][name]["values"], ref_mon["scores"][name]["values"], f"PD non-stream {name}")

            # 3. Streaming /v1/chat/completions MMP parity (chunk 0 prompt events + repeat='once').
            p_str, d_str = self._pd_pair(p_url, d_url, b_port, "/v1/chat/completions", self._chat_body(long_prompt, new_tokens), stream=True)
            self.assertEqual(d_str["content"], ref_str["content"])
            d_role, ref_role = d_str["chunks"][0], ref_str["chunks"][0]
            self.assertEqual((d_role["prompt_token_count"], set(d_role["events"])), (len(long_prompt), set(ref_role["events"])))
            for k in ref_role["events"]:
                self.assertAlmostEqual(d_role["events"][k], ref_role["events"][k], places=2)
            self.assertIn("both_once", d_role["events"])
            for c in d_str["chunks"][1:]:
                self.assertNotIn("both_once", c.get("events", {}))
            out_keys = {k for c in d_str["chunks"][1:] for k in c.get("events", {})}
            self.assertTrue({"both_always", "out_end"} <= out_keys)
            p_sc, d_sc, r_sc = _collect_stream_scores(p_str["chunks"]), _collect_stream_scores(d_str["chunks"]), _collect_stream_scores(ref_str["chunks"])
            for name in NAMES:
                assert_rows_close(p_sc[name] + d_sc[name][len(long_prompt) :], r_sc[name], f"PD stream {name}")
        finally:
            stop_server(d_proc)
            stop_server(p_proc)


if __name__ == "__main__":
    unittest.main(verbosity=3)
