"""Unit tests for SGLang's MMP chat-completions integration: /monitors,
select_monitors guards, monitor_content_stream delta slicing, coalesce_segment
SSE framing, and streaming/non-streaming OpenAIServingChat wiring."""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()  # must precede any import that pulls in sgl_kernel

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import asyncio
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence
from unittest.mock import Mock

from fastapi import Request
import numpy as np
from goodfire_inference.mmp import MonitorConfig, PlatformProbe
from test_serving_chat import _MockTemplateManager, _MockTokenizerManager

from sglang.srt.entrypoints.openai.mmp import (
    coalesce_segment,
    monitor_content_stream,
    non_stream_monitoring_for_meta,
    select_monitors,
)
from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.runtime_context import get_context
from sglang.test.test_utils import CustomTestCase

ON_REQUEST_CONFIG = """
[mmp]
version = 1
[mmp.probes.harm]
monitor_id = "mon_harm"
version = 3
[mmp.monitors.harm]
return_when = "on_request"
event_threshold = 1.5
config = {probe = "harm"}
"""
ALWAYS_CONFIG = ON_REQUEST_CONFIG.replace('"on_request"', '"always"')
PROMPT_CONFIG = ON_REQUEST_CONFIG.replace(
    "[mmp.monitors.harm]", "[mmp.monitors.prompt_harm]"
).replace('config = {probe = "harm"}', 'config = {probe = "harm", on = "prompt"}')
PROBES = (PlatformProbe("harm", "mon_harm", 3),)
PROBES_WIRE = [{"name": "harm", "monitor_id": "mon_harm", "version": 3}]


def _parse_sse(chunks: Sequence[str]) -> List[Dict[str, Any]]:
    return [
        json.loads(c[len("data: ") :])
        for c in chunks
        if c.startswith("data: ") and c.strip() != "data: [DONE]"
    ]


def _choices(chunks: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [c for chunk in chunks for c in chunk.get("choices", [])]


def _events(choice: Dict[str, Any]) -> Dict[str, float]:
    return choice["delta"]["monitoring"].get("events", {})


def _arr(*values: Optional[float]) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in values], dtype=np.float32).reshape(-1, 1)


def _f32(*values: float) -> List[float]:
    return np.array(values, dtype=np.float32).tolist()


def _output(
    text: str,
    scores: Sequence[Optional[float]],
    *,
    index: int = 0,
    finish: bool = False,
    prompt: Sequence[Optional[float]] = (-2.0, -0.5),
    count: Optional[int] = None,
) -> Dict[str, Any]:
    count = len(scores) + 1 if count is None else count
    return {
        "text": text,
        "index": index,
        "output_ids": list(range(100, 100 + count)),
        "meta_info": {
            "id": "chatcmpl-mmp",
            "prompt_tokens": 2,
            "completion_tokens": count,
            "cached_tokens": 0,
            "weight_version": "default",
            "finish_reason": {"type": "stop", "matched": None} if finish else None,
            "probe_scores": _arr(*scores),
            "prompt_probe_scores": _arr(*prompt),
        },
    }


def _outputs() -> List[Dict[str, Any]]:
    return [
        _output("one", []),
        _output("one two three", [2.5, -1.0]),
        _output("one two three four", [2.5, -1.0, 1.8], finish=True),
    ]


def _incremental(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out, text, ids = [], "", 0
    for item in items:
        out.append({**item, "text": item["text"][len(text) :], "output_ids": item["output_ids"][ids:]})
        text, ids = item["text"], len(item["output_ids"])
    return out


async def _source(items):
    for item in items:
        yield item


def _collect_stream(items, monitors, *, prompt_rows=True, prompt_scores=True):
    async def _run():
        return [
            item
            async for item in monitor_content_stream(
                _source(items), monitors, PROBES, prompt_rows=prompt_rows, prompt_scores=prompt_scores, probe_names=("harm",)
            )
        ]

    return asyncio.run(_run())


class _PieceTokenizer:
    is_fast = True
    PIECES = {1: b"one", 2: b" two", 3: b" three", 4: b" four", 5: b"\xe2\x82", 6: b"\xac", 7: b""}

    def decode(self, ids, skip_special_tokens=True, spaces_between_special_tokens=True):
        return b"".join(self.PIECES[i] for i in ids).decode("utf-8", errors="replace")


def _monitor(name: str = "harm", threshold: float = 1.5, **config) -> MonitorConfig:
    return MonitorConfig(name, "on_request", threshold, probe=config.pop("probe", "harm"), **config)


class _MmpEngine:
    """OpenAIServingChat over scripted engine output with a deployed MMP config."""

    def __init__(self, config: Optional[str], incremental: bool = False):
        self.tempdir = tempfile.TemporaryDirectory()
        self.tm = _MockTokenizerManager()
        self.tm.probe_names = ("harm",)
        path = Path(self.tempdir.name) / "mmp.toml"
        if config is not None:
            path.write_text(config)
        self.published = get_context().override_server_args(
            mmp_config=str(path) if config is not None else None,
            incremental_streaming_output=incremental,
        )
        self.published.install()
        self.tm.server_args.incremental_streaming_output = incremental
        self.template = _MockTemplateManager()
        self.template.completion_template_name = None
        self.raw = Mock(spec=Request)
        self.raw.headers = {}
        self.raw.state.provenance_fields = None
        self.adapted: Optional[GenerateReqInput] = None

    def close(self):
        self.published.restore()
        self.tempdir.cleanup()

    def chat(self) -> OpenAIServingChat:
        return OpenAIServingChat(self.tm, self.template)

    @staticmethod
    def request(**kwargs) -> ChatCompletionRequest:
        return ChatCompletionRequest(
            model="model", messages=[{"role": "user", "content": "hi"}], input_ids=[1, 2], **kwargs
        )

    def stream(self, items: List[Dict[str, Any]], **kwargs) -> List[str]:
        self.tm.generate_request.return_value = _source(items)
        chat = self.chat()
        req = self.request(stream=True, **kwargs)
        self.adapted, _ = chat._convert_to_internal_request(req, self.raw)

        async def _collect():
            return [c async for c in chat._generate_chat_stream(self.adapted, req, self.raw)]

        return asyncio.run(_collect())


class MmpCapabilitiesTestCase(CustomTestCase):
    def _get(self, mmp_config: Optional[str]):
        from sglang.srt.entrypoints import http_server

        engine = _MmpEngine(mmp_config)
        self.addCleanup(engine.close)
        raw_req = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(openai_serving_chat=engine.chat())))
        return json.loads(asyncio.run(http_server.mmp_capabilities(raw_req)).body)

    def test_monitors_endpoint_reports_deployed_or_empty(self):
        self.assertEqual(self._get(ALWAYS_CONFIG), {"version": 1, "monitors": ["harm"]})
        for cfg in ("[mmp]\nversion = 1\n", None):
            with self.subTest(cfg=cfg):
                self.assertEqual(self._get(cfg), {"version": 1, "monitors": []})


class MonitorSelectionTestCase(CustomTestCase):
    ON_REQUEST = MonitorConfig("harm", "on_request", 1.5, "harm")

    @staticmethod
    def _req(requested_monitors=None, **flags):
        return SimpleNamespace(
            **({"requested_monitors": requested_monitors, "return_meta_info": False, "return_hidden_states": False} | flags)
        )

    def test_undeployed_refusal_and_hidden_states_rejection(self):
        self.assertIsNone(select_monitors(None, self._req()))
        with self.assertRaisesRegex(ValueError, "--mmp-config"):
            select_monitors(None, self._req(["harm"]))
        with self.assertRaisesRegex(ValueError, "return_hidden_states"):
            select_monitors((self.ON_REQUEST,), self._req(["harm"], return_hidden_states=True))
        self.assertEqual(
            select_monitors((self.ON_REQUEST,), self._req(["harm"], return_meta_info=True)),
            (self.ON_REQUEST,),
        )


class MmpStreamTestCase(CustomTestCase):
    def setUp(self):
        self.engine = _MmpEngine(ON_REQUEST_CONFIG)
        self.addCleanup(self.engine.close)

    def test_streaming_wiring_carries_monitoring_on_every_chunk(self):
        wire = self.engine.stream(
            _outputs(),
            requested_monitors=["harm"],
            return_probe_scores=True,
            stream_options={"include_usage": True},
        )
        self.assertTrue(self.engine.adapted.return_probe_scores)
        self.assertTrue(self.engine.adapted.return_prompt_probe_scores)
        self.assertEqual(wire[-1], "data: [DONE]\n\n")
        self.assertNotIn("probe_scores", "".join(wire))
        chunks = _parse_sse(wire)
        gen = _choices(chunks)
        for choice in gen:
            self.assertIn("monitoring", choice["delta"], choice)
        prompt = _f32(-2.0, -0.5)
        rows = _f32(2.5, -1.0, 1.8)
        self.assertEqual(
            gen[0]["delta"]["monitoring"],
            {"probes": PROBES_WIRE, "prompt_token_count": 2, "scores": {"harm": {"first_position": 0, "values": prompt}}},
        )
        text = [c["delta"] for c in gen if c["delta"].get("content")]
        self.assertEqual([d["content"] for d in text], ["one", " two three", " four"])
        self.assertEqual(text[0]["monitoring"], {})
        self.assertAlmostEqual(text[1]["monitoring"]["events"]["harm"], 2.5, places=6)
        self.assertEqual(text[1]["monitoring"]["scores"], {"harm": {"first_position": 2, "values": rows[:2]}})
        self.assertAlmostEqual(text[2]["monitoring"]["events"]["harm"], 1.8, places=6)
        self.assertEqual(text[2]["monitoring"]["scores"], {"harm": {"first_position": 4, "values": rows[2:]}})
        self.assertEqual((gen[-1]["finish_reason"], gen[-1]["delta"]["monitoring"]), ("stop", {}))
        self.assertEqual((chunks[-1]["choices"], chunks[-1]["usage"]["completion_tokens"]), ([], 4))

    def test_internal_request_flags_and_unmonitored_vs_always_on(self):
        chat = self.engine.chat()
        for fields, want_probe, want_prompt in (
            ({}, False, False),
            ({"requested_monitors": []}, True, False),
            ({"requested_monitors": ["harm"]}, True, False),
            ({"requested_monitors": ["harm"], "return_probe_scores": True}, True, True),
        ):
            with self.subTest(fields=fields):
                adapted, _ = chat._convert_to_internal_request(self.engine.request(**fields), self.engine.raw)
                self.assertEqual(
                    (bool(adapted.return_probe_scores), bool(adapted.return_prompt_probe_scores)),
                    (want_probe, want_prompt),
                )
        # Unmonitored request emits plain chat completion without monitoring keys.
        plain_wire = self.engine.stream(_outputs(), stream_options={"include_usage": True})
        self.assertNotIn("monitoring", "".join(plain_wire))
        # Empty opt-in marks every chunk with no events; always-on runs without opt-in.
        quiet = _choices(_parse_sse(self.engine.stream(_outputs(), requested_monitors=[])))
        self.assertTrue(quiet and all(_events(c) == {} for c in quiet))
        always_engine = _MmpEngine(ALWAYS_CONFIG)
        self.addCleanup(always_engine.close)
        flagged = [c["delta"]["content"] for c in _choices(_parse_sse(always_engine.stream(_outputs()))) if _events(c)]
        self.assertEqual(flagged, [" two three", " four"])

    def test_prompt_events_ride_role_chunk_and_bad_requests_fail_before_inference(self):
        engine = _MmpEngine(PROMPT_CONFIG)
        self.addCleanup(engine.close)
        items = [_output("one", [], prompt=(1.8,), finish=True)]
        role, text, finish = _choices(_parse_sse(engine.stream(items, requested_monitors=["prompt_harm"])))
        self.assertTrue(engine.adapted.return_prompt_probe_scores)
        self.assertTrue(engine.adapted.reduce_prompt_probe_scores)
        self.assertNotIn("scores", role["delta"]["monitoring"])
        self.assertAlmostEqual(_events(role)["prompt_harm"], 1.8, places=6)
        self.assertEqual((text["delta"]["content"], _events(text), finish["finish_reason"]), ("one", {}, "stop"))
        # Unknown monitor fails before calling generate_request.
        with self.assertRaisesRegex(ValueError, "unknown monitors"):
            self.engine.stream(_outputs(), requested_monitors=["nope"])
        self.engine.tm.generate_request.assert_not_called()

    def test_multi_choice_routing_and_midstream_coverage_error(self):
        second = [_output("a", [], index=1), _output("ab", [-1.0], index=1), _output("abc", [-1.0, 2.5], index=1, finish=True)]
        interleaved = [item for pair in zip(_outputs(), second) for item in pair]
        gen = _choices(_parse_sse(self.engine.stream(interleaved, n=2, requested_monitors=["harm"])))
        flagged = [(c["index"], c["delta"].get("content")) for c in gen if _events(c)]
        self.assertEqual(flagged, [(0, " two three"), (0, " four"), (1, "c")])
        # Coverage mismatch aborts stream with SSE error before releasing unscored text.
        bad = _outputs()
        bad[1]["meta_info"]["completion_tokens"] = 9
        chunks = _parse_sse(self.engine.stream(bad, requested_monitors=["harm"]))
        self.assertTrue(any("error" in c for c in chunks))
        self.assertFalse(any(c.get("finish_reason") for c in _choices(chunks)))
        self.assertNotIn(" two three", [c["delta"].get("content") for c in _choices(chunks)])

    def test_reasoning_tool_fragments_and_logprobs_coalesce_in_stream(self):
        self.engine.tm.generate_request.return_value = _source([_outputs()[-1]])
        chat = self.engine.chat()

        async def _fragments(**kwargs):
            for delta, extra in (
                ({"reasoning_content": "reason", "reasoning": "reason"}, {"logprobs": {"content": [{"token": "x"}]}}),
                ({"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "tool", "arguments": "{"}}]}, {}),
                ({"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]}, {}),
            ):
                yield "data: " + json.dumps({"id": "c", "choices": [{"index": 0, "delta": delta, **extra}]}) + "\n\n"

        chat._generate_stream_content = _fragments
        req = self.engine.request(stream=True, requested_monitors=["harm"])

        async def _run():
            return [c async for c in chat._generate_chat_stream(GenerateReqInput(), req, self.engine.raw)]

        seg = _parse_sse(asyncio.run(_run()))[1]["choices"][0]
        self.assertAlmostEqual(_events(seg)["harm"], 2.5, places=6)
        self.assertEqual(seg["delta"]["reasoning_content"], "reason")
        self.assertEqual(seg["delta"]["tool_calls"][0]["function"], {"name": "tool", "arguments": "{}"})
        self.assertEqual(seg["logprobs"]["content"], [{"token": "x"}])

    def test_late_prompt_rows_emit_on_first_complete_output(self):
        """Incremental prompt_probe_scores delta slicing in monitor_content_stream
        emits prompt+output scores from position 0 on the first complete output."""
        prompt = _f32(-2.0, -0.5)
        rows = _f32(2.5, -1.0, 1.8)
        items = [
            _output("one", [], prompt=(-2.0,)),
            _output("one two three", [2.5, -1.0]),
            _output("one two three four", [2.5, -1.0, 1.8], finish=True),
        ]
        expected = [
            {},
            {"probes": PROBES_WIRE, "prompt_token_count": 2, "events": {"harm": 2.5}, "scores": {"harm": {"first_position": 0, "values": prompt + rows[:2]}}},
            {"events": {"harm": 1.8}, "scores": {"harm": {"first_position": 4, "values": rows[2:]}}},
        ]
        gen = _choices(_parse_sse(self.engine.stream(items, requested_monitors=["harm"], return_probe_scores=True)))
        self.assertEqual(gen[0]["delta"]["monitoring"], {})
        got_list = [c["delta"]["monitoring"] for c in gen if c["delta"].get("content")]
        for got, want in zip(got_list, expected):
            self.assertEqual(set(got), set(want))
            for k in ("probes", "prompt_token_count", "scores"):
                self.assertEqual(got.get(k), want.get(k))
            for name, val in want.get("events", {}).items():
                self.assertAlmostEqual(got["events"][name], val, places=6)
        self.assertEqual(gen[-1]["delta"]["monitoring"], {})


class CoalesceSegmentTestCase(CustomTestCase):
    def test_list_fragments_concatenate_and_conflicts_fail(self):
        def _chunk(**delta):
            return "data: " + json.dumps({"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}) + "\n\n"

        merged = json.loads(
            coalesce_segment([_chunk(content="a", internal_content=[1]), _chunk(internal_content=[2])], {}).removeprefix("data: ")
        )["choices"][0]["delta"]
        self.assertEqual((merged["internal_content"], merged["monitoring"]), ([1, 2], {}))
        with self.assertRaisesRegex(ValueError, "role"):
            coalesce_segment([_chunk(role="a"), _chunk(role="b")], {})


class MonitorContentStreamTestCase(CustomTestCase):
    def test_strips_raw_scores_and_preserves_json_nulls(self):
        items = _outputs()
        items[1]["meta_info"]["probe_scores"] = _arr(None, None)
        items[2]["meta_info"]["probe_scores"] = _arr(None, None, 1.8)
        res = _collect_stream(items, (_monitor(),))
        json.dumps(res, allow_nan=False)
        for r in res:
            self.assertNotIn("probe_scores", r["meta_info"])
            self.assertNotIn("prompt_probe_scores", r["meta_info"])

    def test_passes_each_output_at_once_closes_source_and_snapshots_mutable_meta(self):
        consumed, closed = [], []

        async def _gen():
            try:
                for step, item in enumerate(_outputs()):
                    consumed.append(step)
                    yield item
            finally:
                closed.append(True)

        async def _run_close():
            stream = monitor_content_stream(_gen(), (_monitor(),), PROBES, prompt_rows=True, prompt_scores=True, probe_names=("harm",))
            item = await anext(stream)
            self.assertEqual((consumed, item["text"], item["meta_info"]["monitoring"]), ([0], "one", {}))
            self.assertEqual(
                item["meta_info"]["prompt_monitoring"]["scores"],
                {"harm": {"first_position": 0, "values": _f32(-2.0, -0.5)}},
            )
            await stream.aclose()

        asyncio.run(_run_close())
        self.assertEqual(closed, [True])

        # Mutable content/meta_info reused by tokenizer manager is snapshotted per yield.
        async def _mut():
            item = _output("a", [])
            item["meta_info"]["probe_scores"] = []
            yield item
            item["text"] = "ab"
            item["meta_info"]["completion_tokens"] = 2
            item["meta_info"]["probe_scores"].append(_arr(2.5))
            item["meta_info"]["finish_reason"] = {"type": "stop"}
            yield item

        async def _run_mut():
            return [r async for r in monitor_content_stream(_mut(), (_monitor(),), PROBES, prompt_rows=True, prompt_scores=True, probe_names=("harm",))]

        res = asyncio.run(_run_mut())
        self.assertEqual(([r["text"] for r in res], res[0]["meta_info"]["finish_reason"]), (["a", "ab"], None))
        self.assertAlmostEqual(res[1]["meta_info"]["monitoring"]["events"]["harm"], 2.5, places=6)

    def test_speculative_terminal_row(self):
        # Speculative verify may provide a row for the terminal token (len == completion_tokens).
        spec_items = [_output("a", []), _output("ab", [-1.0, 2.5], count=2, finish=True)]
        res = _collect_stream(spec_items, (_monitor(),), prompt_rows=False, prompt_scores=False)
        self.assertEqual(
            res[1]["meta_info"]["monitoring"]["scores"]["harm"],
            {"first_position": 2, "values": _f32(-1.0, 2.5)},
        )

    def test_numpy_chunk_lists_and_reduced_prompt_parity(self):
        # [k, P] float32 chunk lists + [1, P] prompt_reduced=True match dict path.
        monitors = (_monitor("p_harm", threshold=-1.0, on="prompt"), _monitor())
        p_full = np.array([[-2.5], [-0.5]], dtype=np.float32)
        p_red = np.array([[-0.5]], dtype=np.float32)
        c0 = np.array([[2.5], [float("nan")]], dtype=np.float32)
        c1 = np.array([[1.8]], dtype=np.float32)
        chunks_out: List[np.ndarray] = []
        items = [
            {"index": 0, "text": "one", "meta_info": {"prompt_tokens": 2, "completion_tokens": 1, "finish_reason": None, "probe_scores": chunks_out, "prompt_probe_scores": [p_red]}},
            {"index": 0, "text": "two", "meta_info": {"prompt_tokens": 2, "completion_tokens": 3, "finish_reason": None, "probe_scores": chunks_out, "prompt_probe_scores": [p_red]}},
            {"index": 0, "text": "three", "meta_info": {"prompt_tokens": 2, "completion_tokens": 4, "finish_reason": {"type": "stop"}, "probe_scores": chunks_out, "prompt_probe_scores": [p_red]}},
        ]

        async def _src():
            yield items[0]
            chunks_out.append(c0)
            yield items[1]
            chunks_out.append(c1)
            yield items[2]

        async def _run():
            return [x async for x in monitor_content_stream(_src(), monitors, PROBES, prompt_rows=True, prompt_scores=False, probe_names=("harm",), prompt_reduced=True)]

        res = asyncio.run(_run())
        self.assertAlmostEqual(res[0]["meta_info"]["prompt_monitoring"]["events"]["p_harm"], -0.5, places=6)
        self.assertAlmostEqual(res[1]["meta_info"]["monitoring"]["events"]["harm"], 2.5, places=6)
        self.assertEqual(res[1]["meta_info"]["monitoring"]["scores"]["harm"], {"first_position": 2, "values": [2.5, None]})
        self.assertAlmostEqual(res[2]["meta_info"]["monitoring"]["events"]["harm"], 1.8, places=6)
        ns_red = non_stream_monitoring_for_meta(monitors, PROBES, prompt_rows=True, prompt_scores=False, meta={"prompt_tokens": 2, "probe_scores": [c0, c1], "prompt_probe_scores": [p_red]}, probe_names=("harm",), prompt_reduced=True)
        ns_full = non_stream_monitoring_for_meta(monitors, PROBES, prompt_rows=True, prompt_scores=False, meta={"prompt_tokens": 2, "probe_scores": [c0, c1], "prompt_probe_scores": [p_full]}, probe_names=("harm",), prompt_reduced=False)
        self.assertEqual(ns_red, ns_full)


class MmpNonStreamTestCase(CustomTestCase):
    def setUp(self):
        self.engine = _MmpEngine(ON_REQUEST_CONFIG)
        self.addCleanup(self.engine.close)

    def test_non_stream_monitoring_and_meta_info_stripping(self):
        chat, item = self.engine.chat(), _outputs()[-1]
        full = chat._build_chat_response(
            self.engine.request(requested_monitors=["harm"], return_probe_scores=True), [item], 0
        ).model_dump()
        mon = full["choices"][0]["message"]["monitoring"]
        self.assertAlmostEqual(mon["events"]["harm"], 2.5, places=6)
        self.assertEqual((mon["probes"], mon["prompt_token_count"]), (PROBES_WIRE, 2))
        self.assertEqual(mon["scores"], {"harm": {"first_position": 0, "values": _f32(-2.0, -0.5, 2.5, -1.0, 1.8)}})
        self.assertNotIn("probe_scores", json.dumps(full))

        # Default omits prompt scores; plain omits monitoring; empty opt-in omits events.
        default = chat._build_chat_response(self.engine.request(requested_monitors=["harm"]), [item], 0).model_dump()
        self.assertEqual(
            default["choices"][0]["message"]["monitoring"]["scores"],
            {"harm": {"first_position": 2, "values": _f32(2.5, -1.0, 1.8)}},
        )
        self.assertNotIn("monitoring", chat._build_chat_response(self.engine.request(), [item], 0).model_dump()["choices"][0]["message"])
        self.assertNotIn("events", chat._build_chat_response(self.engine.request(requested_monitors=[]), [item], 0).model_dump()["choices"][0]["message"]["monitoring"])

        # return_meta_info strips raw probe keys without altering monitoring; streaming rejects it.
        with_meta = chat._build_chat_response(
            self.engine.request(requested_monitors=["harm"], return_meta_info=True), [item], 0
        ).model_dump()
        meta_info = with_meta["choices"][0]["meta_info"]
        self.assertEqual(meta_info["completion_tokens"], item["meta_info"]["completion_tokens"])
        for k in ("probe_scores", "prompt_probe_scores"):
            self.assertNotIn(k, meta_info)
        self.assertEqual(with_meta["choices"][0]["message"]["monitoring"], default["choices"][0]["message"]["monitoring"])
        for fields in ({}, {"requested_monitors": ["harm"]}):
            with self.assertRaisesRegex(ValueError, "return_meta_info is not supported with streaming"):
                chat._convert_to_internal_request(
                    self.engine.request(stream=True, return_meta_info=True, **fields), self.engine.raw
                )

    def test_kimi_prompt_monitors_use_engine_prompt_length(self):
        engine = _MmpEngine(PROMPT_CONFIG)
        self.addCleanup(engine.close)
        chat = engine.chat()
        chat._uncounted_prompt_tokens = lambda: 3
        item = _output("one", [], finish=True, prompt=(1.8, -1.0, -1.0, -1.0))
        item["meta_info"]["prompt_tokens"] = 4
        res = chat._build_chat_response(
            engine.request(requested_monitors=["prompt_harm"], return_probe_scores=True), [item], 0
        ).model_dump()
        self.assertLess(res["usage"]["prompt_tokens"], 4)
        mon = res["choices"][0]["message"]["monitoring"]
        self.assertAlmostEqual(mon["events"]["prompt_harm"], 1.8, places=6)
        self.assertEqual(mon["prompt_token_count"], 4)


class MmpIncrementalStreamTestCase(CustomTestCase):
    """Incremental vs cumulative streaming parity and _split_unscored_tail."""

    def _stream(self, items, incremental_output: bool, tokenizer: bool):
        engine = _MmpEngine(ON_REQUEST_CONFIG, incremental=incremental_output)
        self.addCleanup(engine.close)
        if tokenizer:
            engine.tm.tokenizer.is_fast = True
            engine.tm.tokenizer.decode.side_effect = _PieceTokenizer().decode
        if incremental_output:
            items = _incremental(items)
        chunks = _parse_sse(engine.stream(items, requested_monitors=["harm"]))
        return [{k: c[k] for k in ("delta", "finish_reason")} for c in _choices(chunks)]

    def _scenarios(self):
        split = _outputs()
        for item, ids in zip(split, ([1], [1, 2, 3], [1, 2, 3, 4])):
            item["output_ids"] = ids
        held_back = _outputs()
        for item, ids in zip(held_back, ([1], [1, 2, 5], [1, 2, 5, 4])):
            item["output_ids"] = ids
        held_back[1]["text"] = "one two"
        first = [_output("one two", [2.5]), _output("one two three", [2.5, -1.0, 1.8], finish=True)]
        for item, ids in zip(first, ([1, 2], [1, 2, 3])):
            item["output_ids"] = ids
        return {
            "whole outputs": (_outputs(), False),
            "first output of two tokens": (first, True),
            "unscored last token split off": (split, True),
            "last token held back by detokenizer": (held_back, True),
        }

    def test_incremental_parity_and_unscored_tail_split(self):
        scenarios = self._scenarios()
        for label, (items, use_tok) in scenarios.items():
            with self.subTest(label):
                cum = self._stream(copy.deepcopy(items), False, use_tok)
                inc = self._stream(copy.deepcopy(items), True, use_tok)
                self.assertEqual(inc, cum)
        # Verify unscored last token splits into its own empty-monitoring segment.
        gen = self._stream(copy.deepcopy(scenarios["unscored last token split off"][0]), True, True)
        text = [c["delta"] for c in gen if c["delta"].get("content")]
        self.assertEqual([d["content"] for d in text], ["one", " two", " three", " four"])
        self.assertEqual((text[0]["monitoring"], text[2]["monitoring"]), ({}, {}))
        self.assertAlmostEqual(text[1]["monitoring"]["events"]["harm"], 2.5, places=6)
        self.assertAlmostEqual(text[3]["monitoring"]["events"]["harm"], 1.8, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
