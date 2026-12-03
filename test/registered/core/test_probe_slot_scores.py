"""Prefix reuse with per-slot probe scores on tiny Llama, including under
SGLANG_TEST_RETRACT (retraction every 16 steps)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.probe_support import (
    ProbeServer,
    assert_matches_cold,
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

register_cuda_ci(est_time=480, stage="base-b", runner_config="1-gpu-small")


class _SlotScoresCase:
    """One server per (decode graph, overlap); subclasses pick them."""

    graph_and_overlap: tuple[str, bool]

    @classmethod
    def setUpClass(cls):
        cls.process = None
        cls._tmp = tempfile.TemporaryDirectory()
        directory = Path(cls._tmp.name)
        cls.model_path, probe_path = write_model_and_probe(directory)
        graph, overlap = cls.graph_and_overlap
        args = ["--cuda-graph-backend-decode", graph, "--cuda-graph-bs-decode", "1", "2", "4"]
        if not overlap:
            args.append("--disable-overlap-schedule")
        cls.process = launch_tiny_probe_server(
            directory=directory,
            model_path=cls.model_path,
            probe_path=probe_path,
            other_args=args,
            env={"SGLANG_TEST_RETRACT": "1", "SGLANG_TEST_RETRACT_INTERVAL": "16"},
        )
        cls.server = ProbeServer()

    @classmethod
    def tearDownClass(cls):
        stop_server(cls.process)
        cls._tmp.cleanup()

    def test_requests_sharing_a_prefix_reuse_it(self):
        self.server.flush()
        shared = prompt_tokens(45)
        self.assertEqual(generate(self, self.server, shared + prompt_tokens(10, seed=1), 4).cached_tokens, 0)
        prompt = shared + prompt_tokens(12, seed=2)
        second = generate(self, self.server, prompt, 6)
        self.assertEqual(second.cached_tokens, 32)
        assert_matches_cold(self, self.server, prompt, second)

    def test_generated_tokens_reused_as_prompt(self):
        self.server.flush()
        prompt = prompt_tokens(37)
        first = generate(self, self.server, prompt, 20)
        continuation = prompt + first.output_ids + [17, 29, 110, 31]
        cached = generate(self, self.server, continuation, 6)
        self.assertGreater(cached.cached_tokens, len(prompt))
        assert_matches_cold(self, self.server, continuation, cached)

    def test_replay_precedes_a_chunked_extend(self):
        self.server.flush()
        prompt = prompt_tokens(99)
        self.assertEqual(generate(self, self.server, prompt[:60], 1).cached_tokens, 0)
        cached = generate(self, self.server, prompt, 5)
        self.assertEqual(cached.cached_tokens, 48)
        assert_matches_cold(self, self.server, prompt, cached)

    def test_retracted_requests_match_uninterrupted_scores(self):
        self.server.flush()
        prompt, new_tokens = prompt_tokens(37), 40
        expected = generate(self, self.server, prompt, new_tokens)
        self.assertEqual(expected.num_retractions, 0)
        for stream in (False, True):
            with self.subTest(stream=stream):
                out = self.server.generate([prompt, prompt], params(new_tokens), stream=stream)
                finished = [c for c in out if c["meta_info"].get("finish_reason")] if stream else out
                self.assertEqual(len(finished), 2)
                results = [result_of(self, prompt, new_tokens, o) for o in finished]
                self.assertTrue(any(r.num_retractions > 0 for r in results))
                for r in results:
                    if not stream:
                        self.assertGreater(r.cached_tokens, 0)
                    assert_scores_close(r, expected)


class TestProbeSlotScores(_SlotScoresCase, CustomTestCase):
    graph_and_overlap = ("full", True)


class TestProbeSlotScoresEager(_SlotScoresCase, CustomTestCase):
    graph_and_overlap = ("disabled", False)


if __name__ == "__main__":
    unittest.main(verbosity=3)
