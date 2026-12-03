"""Engine.generate / async_generate expose and forward probe-score flags."""

import asyncio
import inspect
import unittest

from sglang.srt.entrypoints.engine import Engine
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_RESULT = {"text": "hi", "meta_info": {"probe_scores": {}}}


class _RecordingTokenizerManager:
    def __init__(self):
        self.requests = []

    def generate_request(self, obj, request):
        self.requests.append(obj)

        async def _gen():
            yield _RESULT

        return _gen()


class TestEngineProbeScores(CustomTestCase):
    def setUp(self):
        self.engine = object.__new__(Engine)
        self.engine.tokenizer_manager = _RecordingTokenizerManager()
        self.engine.loop = asyncio.new_event_loop()
        self.engine._resolve_routed_dp_rank = lambda rank: rank

    def tearDown(self):
        self.engine.loop.run_until_complete(self.engine.loop.shutdown_asyncgens())
        self.engine.loop.close()

    def _flags(self):
        req = self.engine.tokenizer_manager.requests[-1]
        self.assertIsInstance(req, GenerateReqInput)
        return req.return_probe_scores, req.return_prompt_probe_scores, req.reduce_prompt_probe_scores

    def test_signatures_declare_probe_score_kwargs(self):
        for method in (Engine.async_generate, Engine.generate):
            params = inspect.signature(method).parameters
            self.assertIn("return_probe_scores", params)
            self.assertIn("return_prompt_probe_scores", params)
            self.assertIn("reduce_prompt_probe_scores", params)
            self.assertIs(params["return_probe_scores"].default, False)
            self.assertIs(params["return_prompt_probe_scores"].default, True)
            self.assertIs(params["reduce_prompt_probe_scores"].default, False)

    def test_generate_defaults_to_no_probe_scores(self):
        self.engine.generate(input_ids=[1, 2, 3])
        self.assertEqual(self._flags(), (False, True, False))

    def test_generate_passes_the_flags(self):
        out = self.engine.generate(
            input_ids=[1, 2, 3],
            return_probe_scores=True,
            return_prompt_probe_scores=False,
            reduce_prompt_probe_scores=True,
        )
        self.assertEqual(out, _RESULT)
        self.assertEqual(self._flags(), (True, False, True))

    def test_async_generate_passes_the_flags(self):
        for prompt_scores, reduce_max in ((True, True), (False, False)):
            out = self.engine.loop.run_until_complete(
                self.engine.async_generate(
                    input_ids=[1, 2, 3],
                    return_probe_scores=True,
                    return_prompt_probe_scores=prompt_scores,
                    reduce_prompt_probe_scores=reduce_max,
                )
            )
            self.assertEqual(out, _RESULT)
            self.assertEqual(self._flags(), (True, prompt_scores, reduce_max))

    def test_streamed_async_generate_passes_the_flags(self):
        async def collect(**kwargs):
            gen = await self.engine.async_generate(
                input_ids=[1, 2, 3], stream=True, **kwargs
            )
            return [chunk async for chunk in gen]

        self.assertEqual(
            self.engine.loop.run_until_complete(collect(return_probe_scores=True)),
            [_RESULT],
        )
        self.assertEqual(self._flags(), (True, True, False))

        self.assertEqual(
            self.engine.loop.run_until_complete(
                collect(return_probe_scores=True, return_prompt_probe_scores=False)
            ),
            [_RESULT],
        )
        self.assertEqual(self._flags(), (True, False, False))


if __name__ == "__main__":
    unittest.main()
