"""HiCache host and file-storage reload replays probe scores in /generate and
monitoring on tiny Llama. Speculative HiCache is in probe_spec_support.py."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.probe_support import (
    FORCED_TOKEN,
    HICACHE_SIZE_ARGS,
    ProbeServer,
    assert_matches_cold,
    assert_rows_close,
    assert_scores_close,
    generate,
    launch_tiny_probe_server,
    params,
    prompt_tokens,
    result_of,
    stop_server,
    write_model_and_probe,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=360, stage="base-b", runner_config="1-gpu-small")

PAGE_SIZE = 16
_CHAT_NEW_TOKENS = 6
_MMP = """
[mmp]
version = 1
[mmp.probes]
max1 = {monitor_id = "mon_max1", version = 1}
meanmax = {monitor_id = "mon_meanmax", version = 1}
[mmp.monitors.prompt]
return_when = "on_request"
event_threshold = 0.0
config = {probe = "max1", on = "prompt"}
[mmp.monitors.output]
return_when = "on_request"
event_threshold = 0.0
config = {probe = "meanmax", on = "output"}
"""


def _evict_device_copies(case, server: ProbeServer) -> None:
    for seed in range(1, 13):
        generate(case, server, prompt_tokens(100, seed=seed), 1)


def _monitored_chat(server: ProbeServer, model_path: str, prompt, *, stream: bool):
    return server.chat(
        {
            "model": model_path,
            "messages": [{"role": "user", "content": "hi"}],
            "input_ids": prompt,
            "requested_monitors": ["prompt", "output"],
            "return_cached_tokens_details": True,
            "temperature": 0,
            "max_completion_tokens": _CHAT_NEW_TOKENS,
            "ignore_eos": True,
            "logit_bias": {str(FORCED_TOKEN): 100},
        },
        stream=stream,
    )


def _assert_chat_matches_cold(case, reloaded, cold, prompt) -> None:
    case.assertEqual((reloaded.content, reloaded.prompt_token_count), (cold.content, len(prompt)))
    for name in ("max1", "meanmax"):
        rows = min(len(reloaded.scores[name]), len(cold.scores[name]))
        case.assertGreaterEqual(rows, len(prompt) + _CHAT_NEW_TOKENS - 1)
        assert_rows_close(reloaded.scores[name][:rows], cold.scores[name][:rows], f"monitoring {name}")


class _HiCacheBase:
    """Shared setup/teardown for tiny Llama HiCache servers."""

    @classmethod
    def _launch(cls, other_args, env=None):
        cls.process = None
        cls._tmp = tempfile.TemporaryDirectory()
        directory = Path(cls._tmp.name)
        cls.model_path, probe_path = write_model_and_probe(directory)
        mmp_path = directory / "mmp.toml"
        mmp_path.write_text(_MMP)
        cls.process = launch_tiny_probe_server(
            directory=directory,
            model_path=cls.model_path,
            probe_path=probe_path,
            mmp_path=mmp_path,
            other_args=("--cuda-graph-backend-decode", "disabled", "--enable-hierarchical-cache", *HICACHE_SIZE_ARGS, "--hicache-write-policy", "write_through", *other_args),
            env=env,
        )
        cls.server = ProbeServer()

    @classmethod
    def tearDownClass(cls):
        stop_server(cls.process)
        cls._tmp.cleanup()


def _assert_host_reload(case, server: ProbeServer) -> None:
    server.flush()
    prompt = prompt_tokens(96)
    case.assertEqual(generate(case, server, prompt[:80], 2).cached_tokens, 0)
    _evict_device_copies(case, server)
    output = server.generate(prompt, params(6))
    case.assertGreater(output["meta_info"]["cached_tokens_details"]["host"], 0)
    cached = result_of(case, prompt, 6, output)
    case.assertEqual(cached.cached_tokens, 80)
    assert_matches_cold(case, server, prompt, cached)


class TestProbeHostCache(_HiCacheBase, CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls._launch(["--hicache-io-backend", "kernel", "--hicache-mem-layout", "page_first"])

    def test_host_cache_hit_replays_loaded_scores(self):
        _assert_host_reload(self, self.server)

    def test_device_and_host_hit_replay_together(self):
        self.server.flush()
        prompt = prompt_tokens(96)
        self.assertEqual(generate(self, self.server, prompt[:80], 2).cached_tokens, 0)
        _evict_device_copies(self, self.server)
        self.assertEqual(generate(self, self.server, prompt[:48] + prompt_tokens(10, seed=13), 1).cached_tokens, 48)
        output = self.server.generate(prompt, params(6))
        details = output["meta_info"]["cached_tokens_details"]
        self.assertGreater(details["device"], 0, details)
        self.assertGreater(details["host"], 0, details)
        cached = result_of(self, prompt, 6, output)
        self.assertEqual(cached.cached_tokens, 80)
        assert_matches_cold(self, self.server, prompt, cached)

    def test_host_hit_reports_scores_in_monitoring(self):
        self.server.flush()
        prompt = prompt_tokens(96)
        cold = _monitored_chat(self.server, self.model_path, prompt, stream=False)
        self.assertEqual(cold.cached_tokens, 0)
        _evict_device_copies(self, self.server)
        for stream in (False, True):
            reloaded = _monitored_chat(self.server, self.model_path, prompt, stream=stream)
            self.assertIsNotNone(reloaded.cached_tokens_details)
            self.assertGreater(reloaded.cached_tokens_details["host"], 0)
            _assert_chat_matches_cold(self, reloaded, cold, prompt)
            _evict_device_copies(self, self.server)


class TestProbeHostCacheNoOverlap(_HiCacheBase, CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls._launch(["--hicache-io-backend", "kernel", "--hicache-mem-layout", "page_first", "--disable-overlap-schedule"])

    def test_host_cache_hit_replays_loaded_scores(self):
        _assert_host_reload(self, self.server)


def _wait_for_pages(directory: Path, pattern: str, count: int) -> None:
    deadline = time.monotonic() + 60
    while len(list(directory.glob(pattern))) < count:
        assert time.monotonic() < deadline, f"timed out waiting for {count} {pattern} in {directory}"
        time.sleep(0.5)


class TestProbeStorageCache(_HiCacheBase, CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.storage_dir = Path(tempfile.mkdtemp(prefix="probe-storage-"))
        cls._launch(
            (
                "--hicache-storage-backend", "file",
                "--hicache-storage-prefetch-policy", "wait_complete",
                "--hicache-storage-backend-extra-config", json.dumps({"prefetch_threshold": PAGE_SIZE}),
            ),
            env={"SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR": str(cls.storage_dir)},
        )

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        import shutil
        shutil.rmtree(cls.storage_dir, ignore_errors=True)

    def test_storage_hit_replays_prefetched_scores(self):
        self.server.flush()
        prompt = prompt_tokens(96, seed=20)
        cold = generate(self, self.server, prompt, 6)
        self.assertEqual(cold.cached_tokens, 0)
        _wait_for_pages(self.storage_dir, "*.probe_*.bin", 6)
        self.server.flush()
        output = self.server.generate(prompt, params(6))
        self.assertGreater(output["meta_info"]["cached_tokens_details"]["storage"], 0)
        cached = result_of(self, prompt, 6, output)
        self.assertEqual(cached.cached_tokens, 80)
        assert_scores_close(cached, cold)

    def test_storage_hit_reports_scores_in_monitoring(self):
        self.server.flush()
        prompt = prompt_tokens(96, seed=21)
        cold = _monitored_chat(self.server, self.model_path, prompt, stream=False)
        self.assertEqual(cold.cached_tokens, 0)
        _wait_for_pages(self.storage_dir, "*.probe_*.bin", 6)
        for stream in (False, True):
            self.server.flush()
            reloaded = _monitored_chat(self.server, self.model_path, prompt, stream=stream)
            self.assertIsNotNone(reloaded.cached_tokens_details)
            self.assertGreater(reloaded.cached_tokens_details["storage"], 0)
            _assert_chat_matches_cold(self, reloaded, cold, prompt)


if __name__ == "__main__":
    unittest.main(verbosity=3)
