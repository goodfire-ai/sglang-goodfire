"""Scheduler side of GPU-folded probe scores: host filing, prefix prompt-score
gather, retract re-prefill, streaming session guard, HiCache load-back prefix,
async D2H copy, and output streamer / tokenizer accumulation."""

from __future__ import annotations

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import sys
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

import sglang.srt.runtime_context as runtime_context
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.probe_aggregation.runtime import (
    ProbePrefixScores,
    _masked_amax_rows,
)
from sglang.srt.layers.probe_types import ProbeIdentity
from sglang.srt.managers.req_types import (
    FINISH_LENGTH,
    FINISH_MATCHED_STR,
    FINISH_MATCHED_TOKEN,
)
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler_components.output_streamer import (
    OutputSink,
    _GenerationStreamAccumulator,
)
from sglang.srt.managers.scheduler_components.probe_rows import (
    ProbeHostStep,
    concat_probe_chunks,
    consume_decode_probe_rows,
    consume_prefill_probe_rows,
    probe_host_step,
)
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase


@pytest.fixture(autouse=True)
def _published_runtime(monkeypatch):
    ctx = runtime_context.RuntimeContext(runtime_context.ParallelContext())
    ctx.set_server_args(ServerArgs(model_path="dummy", device="cpu"))
    monkeypatch.setattr(runtime_context, "_CONTEXT", ctx)


register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_IDENTITY = ProbeIdentity(checkpoint_hash="testhash", names=("l0", "l1"))
_FOLD_IDENTITY = ProbeIdentity(checkpoint_hash="testhash", names=("meanmax",))
_EMPTY = {"l0": [], "l1": []}


def _make_req(
    *,
    return_probe_scores: bool = True,
    return_prompt_probe_scores: bool = True,
    reduce_prompt_probe_scores: bool = False,
    origin_input_ids=(1, 2, 3),
    identity: ProbeIdentity = _IDENTITY,
) -> Req:
    sp = SamplingParams(max_new_tokens=16, temperature=0)
    sp.normalize(None)
    req = Req(
        rid="r",
        origin_input_text="",
        origin_input_ids=array("q", origin_input_ids),
        sampling_params=sp,
        return_probe_scores=return_probe_scores,
        return_prompt_probe_scores=return_prompt_probe_scores,
        reduce_prompt_probe_scores=reduce_prompt_probe_scores,
    )
    req.bind_probe_identity(identity)
    return req


def _rows(*vals: float) -> torch.Tensor:
    return torch.tensor([[float(v), -float(v)] for v in vals], dtype=torch.float32)


def _np_rows(*vals: float) -> np.ndarray:
    return np.array([[float(v), -float(v)] for v in vals], dtype=np.float32)


def _named(*vals: float):
    return {"l0": [float(v) for v in vals], "l1": [-float(v) for v in vals]}


def _mat(chunks, identity: ProbeIdentity = _IDENTITY):
    arr = chunks if isinstance(chunks, np.ndarray) else concat_probe_chunks(chunks, len(identity.names))
    return {n: [None if v != v else v for v in arr[:, c].tolist()] for c, n in enumerate(identity.names)}


def _step(
    aggregated: torch.Tensor,
    *,
    raw: torch.Tensor | None = None,
    prefix_scores: ProbePrefixScores | None = None,
    extend_row_lens: list[int] | None = None,
    extend_reduced_prompt_counts: list[int] | None = None,
) -> ProbeHostStep:
    return probe_host_step(
        logits_output=LogitsProcessorOutput(
            next_token_logits=None,
            probe_scores=raw,
            probe_aggregated=aggregated,
            probe_prefix_scores=prefix_scores,
            probe_extend_row_lens=extend_row_lens,
            probe_extend_reduced_prompt_counts=extend_reduced_prompt_counts,
        )
    )


def _prefill(req, step, *, index=0, row_offset=0, nrows, pos):
    consume_prefill_probe_rows(req=req, index=index, step=step, row_offset=row_offset, nrows=nrows, pos=pos)


def _decode(req, step, *, index=0, accept_len=1, stride=1):
    consume_decode_probe_rows(req=req, index=index, step=step, accept_len=accept_len, stride=stride)


def _make_acc(*, return_probe_scores: bool = True) -> _GenerationStreamAccumulator:
    return _GenerationStreamAccumulator(
        return_logprob=False,
        return_hidden_states=False,
        return_probe_scores=return_probe_scores,
        return_routed_experts=False,
        return_indexer_topk=False,
        return_sampling_mask=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        disaggregation_mode=DisaggregationMode.NULL,
        default_stream_interval=1,
        default_force_stream_interval=50,
        build_request_stats=lambda req: None,
        is_request_level_customized_info_key=lambda key: False,
        output_sink=OutputSink.DETOKENIZER,
        current_weight_version=None,
    )


class TestProbeRowFiling(CustomTestCase):
    def test_nan_inf_and_gpu_fold_precedence(self):
        sparse_id = ProbeIdentity("sparse", ("call",))
        req = _make_req(identity=sparse_id)
        _prefill(req, _step(torch.tensor([[float("nan")], [2.0], [float("inf")]])), nrows=3, pos=0)
        self.assertEqual(_mat(req.prompt_probe_scores, sparse_id), {"call": [None, 2.0, float("inf")]})
        req.output_ids.append(9)
        _decode(req, _step(torch.tensor([[float("nan")]])))
        self.assertEqual(_mat(req.probe_scores, sparse_id), {"call": [None]})

        # Host files probe_aggregated (GPU fold), never raw probe_scores.
        fold_req = _make_req(identity=_FOLD_IDENTITY)
        _prefill(fold_req, _step(torch.tensor([[1.0], [2.0], [1.0]]), raw=torch.tensor([[1.0], [3.0], [0.0]])), nrows=3, pos=0)
        self.assertEqual(_mat(fold_req.prompt_probe_scores, _FOLD_IDENTITY)["meanmax"], [1.0, 2.0, 1.0])
        fold_req.output_ids.append(9)
        _decode(fold_req, _step(torch.tensor([[0.5]]), raw=torch.tensor([[7.0]])))
        self.assertEqual(_mat(fold_req.probe_scores, _FOLD_IDENTITY)["meanmax"], [0.5])

    def test_disabled_and_output_only_requests(self):
        skip = _make_req(return_probe_scores=False)
        _prefill(skip, _step(_rows(1, 2)), nrows=2, pos=0)
        self.assertEqual(_mat(skip.prompt_probe_scores), _EMPTY)
        acc = _make_acc()
        acc._append_probe_rows(skip)
        self.assertEqual((acc.output_probe_scores, acc.output_prompt_probe_scores), ([None], [None]))

        out_only = _make_req(return_prompt_probe_scores=False, origin_input_ids=range(4))
        _prefill(out_only, _step(_rows(3, 4), prefix_scores=ProbePrefixScores(lens=[2], aggregated=_rows(1, 2))), nrows=2, pos=2)
        self.assertEqual(_mat(out_only.prompt_probe_scores), _EMPTY)
        out_only.output_ids.append(9)
        _decode(out_only, _step(_rows(5)))
        acc2 = _make_acc()
        acc2._append_probe_rows(out_only)
        self.assertIsInstance(acc2.output_probe_scores[0], np.ndarray)
        self.assertEqual(acc2.output_probe_scores[0].dtype, np.float32)
        self.assertEqual((_mat(acc2.output_probe_scores[0]), acc2.output_prompt_probe_scores), (_named(5), [None]))

    def test_mixed_batch_prefill_chunked_and_spec_decode(self):
        # Strided spec verify decode: keeps accepted rows, drops rejected drafts, skips unmonitored req.
        want, skip = _make_req(), _make_req(return_probe_scores=False)
        step = _step(torch.arange(20, dtype=torch.float32).reshape(10, 2))
        _decode(want, step, index=0, accept_len=3, stride=5)
        _decode(skip, step, index=1, accept_len=1, stride=5)
        self.assertEqual(_mat(want.probe_scores), {"l0": [0.0, 2.0, 4.0], "l1": [1.0, 3.0, 5.0]})
        self.assertEqual(_mat(skip.probe_scores), _EMPTY)

        # Multi-request extend slicing + prefix gather from position 0.
        r0, r1 = _make_req(origin_input_ids=range(6)), _make_req()
        pref_step = _step(_rows(5, 6, 21, 22, 23), prefix_scores=ProbePrefixScores(lens=[4, 0], aggregated=_rows(1, 2, 3, 4)))
        _prefill(r0, pref_step, index=0, row_offset=0, nrows=2, pos=4)
        _prefill(r1, pref_step, index=1, row_offset=2, nrows=3, pos=0)
        self.assertEqual((_mat(r0.prompt_probe_scores), _mat(r0.probe_scores)), (_named(1, 2, 3, 4, 5, 6), _EMPTY))
        self.assertEqual((_mat(r1.prompt_probe_scores), _mat(r1.probe_scores)), (_named(21, 22, 23), _EMPTY))

        # Chunked prefill accumulates contiguous chunks and rejects gaps.
        chunked = _make_req(origin_input_ids=range(6))
        for pos, rows in ((0, _rows(0, 1, 2)), (3, _rows(3, 4)), (5, _rows(5))):
            _prefill(chunked, _step(rows), nrows=rows.shape[0], pos=pos)
        self.assertEqual((_mat(chunked.prompt_probe_scores), _mat(chunked.probe_scores)), (_named(0, 1, 2, 3, 4, 5), _EMPTY))
        bad = _make_req(origin_input_ids=range(6))
        _prefill(bad, _step(_rows(0, 1, 2)), nrows=3, pos=0)
        with self.assertRaisesRegex(ValueError, "not contiguous"):
            _prefill(bad, _step(_rows(4)), nrows=1, pos=4)

    def test_retract_reprefill_partial_all_cached_and_gap(self):
        # Partial prompt reuse after retract splits prompt & output rows and continues decoding.
        req = _make_req()
        _prefill(req, _step(_rows(1, 2, 3)), nrows=3, pos=0)
        req.output_ids.extend([10, 11, 12, 13])
        for v in (10, 11, 12):
            _decode(req, _step(_rows(v)))
        req.reset_for_retract()
        self.assertEqual((_mat(req.prompt_probe_scores), _mat(req.probe_scores)), (_EMPTY, _named(10, 11, 12)))
        _prefill(req, _step(_rows(2, 3, 10, 11, 12, 13), prefix_scores=ProbePrefixScores(lens=[1], aggregated=_rows(1))), nrows=6, pos=1)
        self.assertEqual((_mat(req.prompt_probe_scores), _mat(req.probe_scores)), (_named(1, 2, 3), _named(10, 11, 12, 13)))
        req.output_ids.append(14)
        _decode(req, _step(_rows(14)))
        self.assertEqual(_mat(req.probe_scores), _named(10, 11, 12, 13, 14))

        # Full prompt + first output cached, chunked re-prefill over remaining output.
        r2 = _make_req()
        r2.output_ids.extend([10, 11, 12, 13])
        r2.probe_scores, r2.probe_scores_len = [_np_rows(10, 11, 12)], 3
        r2.reset_for_retract()
        for pos, st in ((4, _step(_rows(11, 12), prefix_scores=ProbePrefixScores(lens=[4], aggregated=_rows(1, 2, 3, 10)))), (6, _step(_rows(13)))):
            _prefill(r2, st, nrows=st.aggregated.shape[0], pos=pos)
        self.assertEqual((_mat(r2.prompt_probe_scores), _mat(r2.probe_scores)), (_named(1, 2, 3), _named(10, 11, 12, 13)))

        # Gap in output rows during retract re-prefill fails loudly.
        r3 = _make_req()
        r3.output_ids.extend([10, 11, 12, 13])
        r3.probe_scores, r3.probe_scores_len = [_np_rows(10)], 1
        r3.reset_for_retract()
        with self.assertRaises(ValueError):
            _prefill(r3, _step(_rows(12, 13)), nrows=2, pos=5)

    def test_reduced_prompt_max_negative_nan_chunked_and_prefix(self):
        # Negative logits, all-NaN column, prefix hit + chunked prefill match full prompt max.
        tri_id = ProbeIdentity("tri", ("neg", "all_nan", "mix"))
        full = torch.tensor(
            [
                [-5.0, float("nan"), float("nan")],
                [-2.0, float("nan"), -4.0],
                [-9.0, float("nan"), 1.5],
                [-1.5, float("nan"), float("nan")],
                [-3.0, float("nan"), 0.5],
            ],
            dtype=torch.float32,
        )
        want = _masked_amax_rows(full).numpy()
        req = _make_req(origin_input_ids=range(5), identity=tri_id, reduce_prompt_probe_scores=True)
        # Prefix covers [0, 2), chunk 1 covers [2, 4), chunk 2 covers [4, 5).
        st1 = _step(
            _masked_amax_rows(full[2:4]),
            prefix_scores=ProbePrefixScores(lens=[1], aggregated=_masked_amax_rows(full[:2]), reduced_prompt_counts=[2]),
            extend_row_lens=[1],
            extend_reduced_prompt_counts=[2],
        )
        _prefill(req, st1, nrows=1, pos=2)
        # Partial prompt is not emitted yet.
        a_mid = _make_acc()
        a_mid._append_probe_rows(req)
        self.assertEqual(a_mid.output_prompt_probe_scores, [None])
        st2 = _step(_masked_amax_rows(full[4:5]), extend_row_lens=[1], extend_reduced_prompt_counts=[1])
        _prefill(req, st2, nrows=1, pos=4)
        a_done = _make_acc()
        a_done._append_probe_rows(req)
        emitted = a_done.output_prompt_probe_scores[0]
        self.assertEqual((emitted.shape, emitted.dtype), ((1, 3), np.float32))
        np.testing.assert_allclose(emitted, want, equal_nan=True)
        self.assertTrue(np.isnan(emitted[0, 1]))
        # Subsequent decode step emits None for prompt scores.
        a_next = _make_acc()
        a_next._append_probe_rows(req)
        self.assertEqual(a_next.output_prompt_probe_scores, [None])


class TestProbeSessionsAndLoadBack(CustomTestCase):
    def test_streaming_session_rejected_when_probes_installed(self):
        from sglang.srt.managers.io_struct import OpenSessionReqInput, OpenSessionReqOutput
        from sglang.srt.managers.scheduler import Scheduler

        opened = []
        scheduler = SimpleNamespace(
            probe_identity=_IDENTITY,
            session_controller=SimpleNamespace(open=lambda r: (opened.append(r), OpenSessionReqOutput(session_id=r.session_id, success=True))[1]),
            enable_session_radix_cache=False,
        )
        streaming = OpenSessionReqInput(capacity_of_str_len=16, session_id="s", streaming=True)
        plain = OpenSessionReqInput(capacity_of_str_len=16, session_id="p")
        self.enterContext(patch("sglang.srt.managers.scheduler.get_parallel", return_value=SimpleNamespace(pp_rank=0, tp_rank=0, attn_cp_rank=0)))
        self.assertFalse(Scheduler.open_session(scheduler, streaming).success)
        self.assertEqual(opened, [])
        self.assertTrue(Scheduler.open_session(scheduler, plain).success)
        scheduler.probe_identity = None
        self.assertTrue(Scheduler.open_session(scheduler, streaming).success)
        self.assertEqual(opened, [plain, streaming])

    def test_hicache_load_back_prefix_hit_output_only_and_mismatch(self):
        for device_hit, loaded in ((4, 4), (0, 8)):
            with self.subTest(device_hit=device_hit):
                req = _make_req(origin_input_ids=range(1, 13))
                req.refresh_fill_ids()
                req.probe_prefix_len = req.prefix_len = device_hit
                req.prefix_len += loaded
                req.extend_probe_prefix(loaded)
                hit = req.take_probe_prefix_hit()
                self.assertEqual((hit.length, hit.last_token_id, hit.gather_token_ids.tolist()), (8, 8, list(range(1, 9))))
                self.assertIsNone(req.take_probe_prefix_hit())

        # Output-only monitor skips prompt score gather.
        out_only = _make_req(return_prompt_probe_scores=False, origin_input_ids=range(1, 13))
        out_only.refresh_fill_ids()
        out_only.probe_prefix_len = out_only.prefix_len = 8
        hit = out_only.take_probe_prefix_hit()
        self.assertEqual((hit.length, hit.last_token_id, hit.gather_token_ids), (8, 8, None))

        # Unjoined load-back fails loudly.
        bad = _make_req(origin_input_ids=range(1, 13))
        bad.refresh_fill_ids()
        bad.probe_prefix_len = bad.prefix_len = 4
        bad.prefix_len += 4
        with self.assertRaisesRegex(RuntimeError, "probe prefix hit of 4 tokens"):
            bad.take_probe_prefix_hit()


class TestProbeHostCopyAndStreamer(CustomTestCase):
    def _copy(self, logits, *, copy_probe_scores: bool):
        result = GenerationBatchResult(
            logits_output=logits, next_token_ids=torch.tensor([4]), copy_done=SimpleNamespace(record=lambda: None)
        )
        copied = []
        with patch("sglang.srt.managers.utils._async_d2h", side_effect=lambda t: (copied.append(t), t.clone())[1]):
            result.copy_to_cpu(return_logprob=False, return_hidden_states=False, copy_probe_scores=copy_probe_scores)
        return copied

    def test_copy_moves_fold_and_gathered_only_when_kept(self):
        raw = torch.tensor([[1.0]])
        for keep in (True, False):
            with self.subTest(copy_probe_scores=keep):
                agg, gathered = torch.tensor([[2.0]]), torch.tensor([[3.0]])
                logits = LogitsProcessorOutput(
                    next_token_logits=None, probe_scores=raw, probe_aggregated=agg,
                    probe_prefix_scores=ProbePrefixScores(lens=[1], aggregated=gathered),
                )
                copied = self._copy(logits, copy_probe_scores=keep)
                self.assertFalse(any(t is raw for t in copied))
                self.assertEqual(any(t is agg for t in copied), keep)
                self.assertEqual(any(t is gathered for t in copied), keep)
                self.assertEqual(logits.probe_prefix_scores.lens, [1])
                self.assertEqual(logits.probe_aggregated is agg, not keep)

    def test_accumulator_terminal_trim_incremental_delta_and_overstream_error(self):
        # Finished request trims terminal token and rejected drafts past finished_len.
        req = _make_req()
        req.prompt_probe_scores = [np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)]
        req.prompt_probe_scores_len = 3
        req.output_ids = array("q", [7, 8, 9, 10, 11])
        req.probe_scores = [np.array([[10.0, 11.0], [12.0, 13.0], [14.0, 15.0], [16.0, 17.0]], dtype=np.float32)]
        req.probe_scores_len = 4
        req.finished_reason, req.finished_len = FINISH_LENGTH(3), 3
        acc = _make_acc()
        acc._append_probe_rows(req)
        self.assertEqual(_mat(acc.output_probe_scores[0]), {"l0": [10.0, 12.0], "l1": [11.0, 13.0]})
        self.assertEqual(_mat(acc.output_prompt_probe_scores[0]), {"l0": [1.0, 3.0, 5.0], "l1": [2.0, 4.0, 6.0]})

        # Streaming sends prompt rows once and decode deltas incrementally (including post-retract).
        s_req = _make_req()
        s_req.stream = True
        s_req.prompt_probe_scores, s_req.prompt_probe_scores_len = [_np_rows(1, 3, 5)], 3
        s_req.output_ids = array("q", [7, 8, 9])
        s_req.probe_scores, s_req.probe_scores_len = [_np_rows(10, 12)], 2
        a1 = _make_acc()
        a1._append_probe_rows(s_req)
        self.assertEqual((_mat(a1.output_prompt_probe_scores[0]), _mat(a1.output_probe_scores[0])), (_named(1, 3, 5), _named(10, 12)))
        s_req.output_ids.extend([10, 11])
        s_req.probe_scores.append(_np_rows(14, 16))
        s_req.probe_scores_len = 4
        a2 = _make_acc()
        a2._append_probe_rows(s_req)
        self.assertEqual((a2.output_prompt_probe_scores, _mat(a2.output_probe_scores[0])), ([None], _named(14, 16)))
        s_req.prompt_probe_scores, s_req.prompt_probe_scores_len = [_np_rows(1, 3, 5)], 3
        s_req.output_ids.append(12)
        s_req.probe_scores.append(_np_rows(18))
        s_req.probe_scores_len = 5
        s_req.finished_reason = FINISH_LENGTH(6)
        a3 = _make_acc()
        a3._append_probe_rows(s_req)
        self.assertEqual((a3.output_prompt_probe_scores, _mat(a3.output_probe_scores[0])), ([None], _named(18)))

        # Trimming below already-streamed rows fails loudly.
        over = _make_req()
        over.stream, over.output_ids = True, array("q", [7, 8, 9])
        over.probe_scores, over.probe_scores_len = [_np_rows(10, 12)], 2
        _make_acc()._append_probe_rows(over)
        over.finished_reason, over.finished_len = FINISH_LENGTH(1), 1
        with self.assertRaisesRegex(RuntimeError, "were streamed"):
            _make_acc()._append_probe_rows(over)

    def test_a_finished_request_scores_its_open_span_on_its_terminal_token(self):
        """Span probes: no forward folds the terminal token, so its row is
        the score of the span the request left open, from the last fold step."""
        req = _make_req(return_prompt_probe_scores=False)
        req.output_ids = array("q", [7, 8])
        step = _step(_rows(10), extend_row_lens=None)
        step = ProbeHostStep(
            aggregated=step.aggregated, prefix_scores=None, open_rows=_np_rows(42)
        )
        _prefill(req, step, nrows=1, pos=3)  # the first output token's row
        self.assertEqual(req.probe_open_row[0], 4)
        req.finished_reason = FINISH_LENGTH(2)
        acc = _make_acc()
        acc._append_probe_rows(req)
        self.assertEqual(_mat(acc.output_probe_scores[0]), _named(10, 42))
        again = _make_acc()
        again._append_probe_rows(req)  # a later output of the finished request
        self.assertEqual(again.output_probe_scores, [None])

        # no span open (NaN), or the held row is not the terminal token's: none
        for open_rows, outputs in ((_np_rows(float("nan")), 2), (_np_rows(42), 3)):
            with self.subTest(outputs=outputs):
                other = _make_req(return_prompt_probe_scores=False)
                other.output_ids = array("q", [7, 8, 9][:outputs])
                _decode(other, ProbeHostStep(aggregated=_np_rows(10), prefix_scores=None, open_rows=open_rows))
                other.finished_reason = FINISH_LENGTH(outputs)
                acc = _make_acc()
                acc._append_probe_rows(other)
                self.assertEqual(_mat(acc.output_probe_scores[0]), _named(10))

    def _spec_run(self, accepts, *, stream_after=None):
        """Prefill's first token, then speculative verify runs that accept ``accepts``
        tokens each, against ``max_new_tokens=16``. Folded row k is ``k``; the fold
        reads the open span at the length budget (42)."""
        req = _make_req(return_prompt_probe_scores=False)
        req.stream = stream_after is not None
        req.output_ids = array("q", [7])
        rows_sent = []
        for step_index, k in enumerate(accepts):
            first = req.probe_scores_len
            req.output_ids.extend([8] * k)
            req.update_finish_state(k)
            aggregated = np.stack([np.arange(first, first + k, dtype=np.float32)] * 2, axis=1)
            step = ProbeHostStep(aggregated=aggregated, prefix_scores=None, open_rows=_np_rows(42))
            _decode(req, step, accept_len=k, stride=k)
            if req.finished() or (stream_after is not None and step_index == stream_after):
                acc = _make_acc()
                acc._append_probe_rows(req)
                if acc.output_probe_scores[0] is not None:
                    rows_sent.append(acc.output_probe_scores[0][:, 0])
            if req.finished():
                break
        return req, np.concatenate(rows_sent)

    def test_a_verify_run_past_max_new_tokens_still_scores_the_open_span(self):
        """Speculative decoding accepts whole runs, so the last one can cross
        max_new_tokens: the request keeps 16 tokens but folded rows of more. The
        terminal token's row is the open span read at the budget; rows of dropped
        tokens are never sent."""
        for accepts in ([3] * 5, [4] * 4, [5, 5, 6], [2, 7, 7], [16], [20]):
            with self.subTest(accepts=accepts):
                req, sent = self._spec_run(accepts)
                self.assertEqual(len(req.output_ids_through_stop), 16)
                np.testing.assert_array_equal(sent, [*range(15), 42])
        # a stream that already sent rows before the crossing run
        req, sent = self._spec_run([4, 4, 4, 4], stream_after=1)
        np.testing.assert_array_equal(sent, [*range(15), 42])

    def test_a_stop_string_inside_a_verify_run_still_scores_the_cut_reply(self):
        """A stop string inside an accepted run trims tokens the fold already read: the
        terminal row is the open span read after the run or, per column, the score of a
        span the trimmed tokens closed. A stop token there sends no terminal row."""
        nan = float("nan")
        cases = (
            (FINISH_MATCHED_STR(matched="x"), [0, 1, 2, 3, 4], 42, [0, 1, 42]),
            (FINISH_MATCHED_STR(matched="x"), [0, 1, nan, 33, nan], nan, [0, 1, 33]),
            (FINISH_MATCHED_TOKEN(matched=9), [0, 1, 2, 3, 4], 42, [0, 1]),
        )
        for reason, folded, open_value, want in cases:
            with self.subTest(reason=type(reason).__name__, open_value=open_value):
                req = _make_req(return_prompt_probe_scores=False)
                req.output_ids = array("q", [7, 8, 8, 8, 8, 8])
                step = ProbeHostStep(
                    aggregated=_np_rows(*folded), prefix_scores=None, open_rows=_np_rows(open_value)
                )
                _decode(req, step, accept_len=5, stride=5)
                req.finished_reason, req.finished_len = reason, 3
                acc = _make_acc()
                acc._append_probe_rows(req)
                self.assertEqual(_mat(acc.output_probe_scores[0]), _named(*want))

    def test_tokenizer_accumulates_probe_rows(self):
        from sglang.srt.managers.io_struct import BatchStrOutput

        state, meta = SimpleNamespace(probe_scores=None, prompt_probe_scores=None, probe_prompt_events=None), {}
        empty = np.empty((0, 2), dtype=np.float32)
        for rows, prompt_rows in ((_np_rows(1, 2), _np_rows(7, 8)), (empty, None), (_np_rows(3), None)):
            recv = MagicMock(spec=BatchStrOutput, output_probe_scores=[rows], output_prompt_probe_scores=[prompt_rows], output_probe_prompt_events=None)
            TokenizerManager._add_probe_scores_to_meta_info(meta, state, recv, 0)
        self.assertEqual(len(meta["probe_scores"]), 2)
        self.assertEqual((_mat(meta["probe_scores"]), _mat(meta["prompt_probe_scores"])), (_named(1, 2, 3), _named(7, 8)))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
