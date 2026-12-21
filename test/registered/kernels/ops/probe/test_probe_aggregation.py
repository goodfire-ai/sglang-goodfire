# SPDX-License-Identifier: Apache-2.0
"""GPU tests for ProbeAggregationManager: prefill/chunked/decode/chain-verify
folds, prefix checkpoint resume & prompt-score gather, pure-attention vs
hybrid-SSM pool wiring, CUDA graph replay, and device-side safety asserts."""

import functools
import subprocess
import sys
import textwrap
import unittest
from types import SimpleNamespace
from typing import Callable, Optional

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.probe_aggregation.runtime import ProbeAggregationManager
from sglang.srt.managers.schedule_batch import ProbePrefixHit
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.probe_support import inference_aggregation
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_MAX1 = {"kind": "meanmax", "window_size": 1}
_FULL_SPECS = (_MAX1, {"kind": "meanmax", "window_size": 4}, {"kind": "meanmax", "window_size": 8})
_KV_CAPACITY = 1 << 16
_next_kv_slot = [1]


def _reference_fold(specs: tuple[dict, ...], scores: torch.Tensor, tokens: list[int]) -> torch.Tensor:
    import goodfire_inference

    ids = torch.tensor(tokens, dtype=torch.int64, device=scores.device)
    cu = torch.tensor([0, len(tokens)], dtype=torch.int32, device=scores.device)
    out, _, _ = goodfire_inference.probe_fold_prefill(_probe_set(specs, scores.device), scores.contiguous(), ids, cu)
    return out.cpu().double()


def _probe_set(specs: tuple[dict, ...], device="cuda"):
    import goodfire_inference

    return goodfire_inference.ProbeSet(
        [
            goodfire_inference.Probe.from_checkpoint(
                {"weight": torch.zeros(1, 8), "bias": torch.zeros(1), "aggregation": inference_aggregation(spec)},
                device,
            )
            for spec in specs
        ]
    )


@functools.cache
def _req_to_token_table() -> torch.Tensor:
    return torch.zeros((16, 256), dtype=torch.int32, device="cuda")


def _new_manager(specs=_FULL_SPECS, *, pool_size: int = 6, page_size: int = 4, **kwargs) -> ProbeAggregationManager:
    return ProbeAggregationManager(
        probe_set=_probe_set(specs),
        pool_size=pool_size,
        kv_token_capacity=_KV_CAPACITY,
        req_to_token=_req_to_token_table(),
        device="cuda",
        page_size=page_size,
        **kwargs,
    )


def _tokens(length: int, seed: int = 0) -> list[int]:
    filler = [3, 12, 5, 50000, 6, 1, 2, 10]
    return [filler[(i + seed) % len(filler)] for i in range(length)]


def _alloc_kv(n: int) -> torch.Tensor:
    start = _next_kv_slot[0]
    _next_kv_slot[0] += n
    assert _next_kv_slot[0] <= _KV_CAPACITY
    return torch.arange(start, start + n, device="cuda", dtype=torch.int64)


class _Sequence:
    def __init__(self, specs: tuple[dict, ...], tokens: list[int]):
        self.specs = specs
        self.tokens = list(tokens)
        self.scores = torch.randn((len(tokens), len(specs)), device="cuda")
        self.kv_slots = _alloc_kv(len(tokens))
        self.expected = _reference_fold(specs, self.scores, self.tokens)

    def sharing(self, prefix_len: int, suffix: list[int]) -> "_Sequence":
        other = _Sequence(self.specs, self.tokens[:prefix_len] + suffix)
        other.scores[:prefix_len] = self.scores[:prefix_len]
        other.kv_slots[:prefix_len] = self.kv_slots[:prefix_len]
        other.expected = _reference_fold(self.specs, other.scores, other.tokens)
        return other


class _Chunk:
    def __init__(self, seq: _Sequence, *, slot: int, prefix: int, length: int, prefix_hit: bool = False):
        self.seq, self.slot, self.prefix, self.length, self.prefix_hit = seq, slot, prefix, length, prefix_hit


class _Block:
    def __init__(self, seq: _Sequence, *, slot: int, prefix: int, commit: int, rejected: list[int]):
        self.seq, self.slot, self.prefix, self.commit, self.rejected = seq, slot, prefix, commit, rejected
        self.rejected_scores = torch.randn((len(rejected), len(seq.specs)), device="cuda") * 50.0


def _map_positions(entries: list[tuple[int, _Sequence]]) -> None:
    table = _req_to_token_table()
    for slot, seq in entries:
        table[slot, : len(seq.tokens)] = seq.kv_slots.to(torch.int32)


def _out_cache_loc(chunks: list[_Chunk]) -> torch.Tensor:
    return torch.cat([c.seq.kv_slots[c.prefix : c.prefix + c.length] for c in chunks])


def _make_extend(slots, prefixes, lengths, hits, out_cache_loc, input_ids, **extra) -> SimpleNamespace:
    dev = input_ids.device
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        batch_size=len(slots),
        req_pool_indices=torch.tensor(slots, device=dev),
        extend_seq_lens=torch.tensor(lengths, device=dev, dtype=torch.int32),
        extend_prefix_lens=torch.tensor(prefixes, device=dev, dtype=torch.int32),
        extend_seq_lens_cpu=list(lengths),
        extend_prefix_lens_cpu=list(prefixes),
        probe_prefix_hits=hits,
        out_cache_loc=out_cache_loc,
        global_num_tokens_cpu=None,
        input_ids=input_ids,
        **extra,
    )


def _make_decode(slots, seq_lens, out_cache_loc, input_ids, **extra) -> SimpleNamespace:
    dev = input_ids.device
    return SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        batch_size=len(slots),
        req_pool_indices=torch.tensor(slots, device=dev),
        seq_lens=torch.tensor(seq_lens, device=dev, dtype=torch.int32),
        seq_lens_cpu=list(seq_lens),
        out_cache_loc=out_cache_loc,
        global_num_tokens_cpu=None,
        input_ids=input_ids,
        **extra,
    )


def _extend_batch(chunks: list[_Chunk]) -> SimpleNamespace:
    hits = [
        ProbePrefixHit(
            length=c.prefix,
            last_token_id=c.seq.tokens[c.prefix - 1],
            gather_token_ids=torch.tensor(c.seq.tokens[: c.prefix], dtype=torch.int64),
        )
        if c.prefix_hit
        else None
        for c in chunks
    ]
    ids = torch.tensor(
        [t for c in chunks for t in c.seq.tokens[c.prefix : c.prefix + c.length]],
        device="cuda",
        dtype=torch.int64,
    )
    return _make_extend(
        [c.slot for c in chunks], [c.prefix for c in chunks], [c.length for c in chunks], hits, _out_cache_loc(chunks), ids
    )


def _decode_batch(chunks: list[_Chunk]) -> SimpleNamespace:
    assert all(c.length == 1 and not c.prefix_hit for c in chunks)
    ids = torch.tensor([c.seq.tokens[c.prefix] for c in chunks], device="cuda", dtype=torch.int64)
    return _make_decode([c.slot for c in chunks], [c.prefix + 1 for c in chunks], _out_cache_loc(chunks), ids)


def _single_extend(req_to_token: torch.Tensor, slot: int, prefix: int, length: int, ids: torch.Tensor, hit: Optional[ProbePrefixHit] = None, **extra) -> SimpleNamespace:
    return _make_extend([slot], [prefix], [length], [hit], req_to_token[slot, prefix : prefix + length].long(), ids[prefix : prefix + length], **extra)


def _single_decode(req_to_token: torch.Tensor, slot: int, pos: int, ids: torch.Tensor, **extra) -> SimpleNamespace:
    return _make_decode([slot], [pos + 1], req_to_token[slot, pos : pos + 1].long(), ids[pos : pos + 1], **extra)


def _packed_scores(chunks: list[_Chunk]) -> torch.Tensor:
    return torch.cat([c.seq.scores[c.prefix : c.prefix + c.length] for c in chunks]).contiguous()


def _run_output(manager: ProbeAggregationManager, chunks: list[_Chunk]) -> LogitsProcessorOutput:
    decode = all(c.length == 1 and not c.prefix_hit for c in chunks)
    batch = _decode_batch(chunks) if decode else _extend_batch(chunks)
    out = LogitsProcessorOutput(next_token_logits=None, probe_scores=_packed_scores(chunks))
    _map_positions([(c.slot, c.seq) for c in chunks])
    manager.process(out, batch)
    return out


def _assert_folded(case, chunks: list[_Chunk], output: LogitsProcessorOutput) -> None:
    def _cmp(actual: torch.Tensor, seq: _Sequence, start: int, label: str):
        torch.testing.assert_close(
            actual.cpu().double(), seq.expected[start : start + actual.shape[0]],
            rtol=2e-4, atol=2e-5, msg=lambda m: f"{label}: {m}",
        )

    row = 0
    for i, c in enumerate(chunks):
        _cmp(output.probe_aggregated[row : row + c.length], c.seq, c.prefix, f"req {i} rows")
        row += c.length
    ps = output.probe_prefix_scores
    if not any(c.prefix_hit for c in chunks):
        case.assertIsNone(ps)
        return
    case.assertEqual(ps.lens, [c.prefix if c.prefix_hit else 0 for c in chunks])
    row = 0
    for i, c in enumerate(chunks):
        if c.prefix_hit:
            _cmp(ps.aggregated[row : row + c.prefix], c.seq, 0, f"req {i} prefix")
            row += c.prefix
    case.assertEqual(row, int(ps.aggregated.shape[0]))


def _run_verify(
    manager: ProbeAggregationManager,
    blocks: list[_Block],
    *,
    stride: int,
    padding_rows: int = 0,
    dp_attention: bool = False,
    reassign: Optional[Callable[[], None]] = None,
) -> torch.Tensor:
    scores = torch.cat(
        [torch.cat((b.seq.scores[b.prefix : b.prefix + b.commit], b.rejected_scores)) for b in blocks]
        + [torch.randn((padding_rows, len(blocks[0].seq.specs)), device="cuda")]
    )
    out = LogitsProcessorOutput(next_token_logits=None, probe_scores=scores)
    _map_positions([(b.slot, b.seq) for b in blocks])
    table = _req_to_token_table()
    verify_slots = torch.stack([table[b.slot, b.prefix : b.prefix + stride].clone() for b in blocks])
    if reassign is not None:
        reassign()
    manager.process_chain_verify(
        out,
        req_pool_indices=torch.tensor([b.slot for b in blocks], device="cuda"),
        prefix_lens=torch.tensor([b.prefix for b in blocks], device="cuda"),
        verify_tokens=torch.tensor(
            [b.seq.tokens[b.prefix : b.prefix + b.commit] + b.rejected for b in blocks],
            device="cuda",
            dtype=torch.int64,
        ),
        verify_slots=verify_slots,
        commit_lens=torch.tensor([b.commit for b in blocks], device="cuda", dtype=torch.int32),
        dp_attention=dp_attention,
    )
    return out.probe_aggregated


_TRIP_PREAMBLE = """
from types import SimpleNamespace
import goodfire_inference, torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.probe_aggregation.runtime import ProbeAggregationManager
from sglang.srt.managers.schedule_batch import ProbePrefixHit
from sglang.srt.model_executor.forward_mode import ForwardMode

def new_manager(req_to_token, page_size):
    probe = goodfire_inference.Probe.from_checkpoint(
        {"weight": torch.zeros(1, 8), "bias": torch.zeros(1), "aggregation": {"type": "meanmax", "window": 4, "reset": "never"}},
        "cuda",
    )
    return ProbeAggregationManager(
        probe_set=goodfire_inference.ProbeSet([probe]),
        pool_size=4, kv_token_capacity=128, req_to_token=req_to_token, device="cuda", page_size=page_size,
    )

def extend(manager, req_to_token, slot, tokens, prefix, *, prefix_hit=False):
    n = len(tokens) - prefix
    hit = ProbePrefixHit(length=prefix, last_token_id=tokens[prefix - 1], gather_token_ids=torch.tensor(tokens[:prefix])) if prefix_hit else None
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND, batch_size=1,
        req_pool_indices=torch.tensor([slot], device="cuda"),
        extend_seq_lens=torch.tensor([n], device="cuda", dtype=torch.int32),
        extend_prefix_lens=torch.tensor([prefix], device="cuda", dtype=torch.int32),
        extend_seq_lens_cpu=[n], probe_prefix_hits=[hit],
        out_cache_loc=req_to_token[slot, prefix : len(tokens)].long(),
        global_num_tokens_cpu=None, input_ids=torch.tensor(tokens[prefix:], device="cuda", dtype=torch.int64),
    )
    manager.process(LogitsProcessorOutput(next_token_logits=None, probe_scores=torch.randn(n, 1, device="cuda")), batch)
    torch.cuda.synchronize()
"""


def _assert_trips(case, setup: str, body: str) -> subprocess.CompletedProcess:
    script = _TRIP_PREAMBLE + textwrap.dedent(setup) + textwrap.dedent(body) + '\nprint("unreachable", flush=True)\n'
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300)
    case.assertIn("valid steps ok", proc.stdout, proc.stderr)
    case.assertNotIn("unreachable", proc.stdout)
    case.assertNotEqual(proc.returncode, 0)
    case.assertIn("device-side assert", proc.stderr)
    return proc


class _DummyMambaPool:
    """Minimal MambaPool stub capturing register_slot_state for hybrid-SSM wiring."""

    def __init__(self, size: int = 8):
        self.size = size
        self.registered = []

    def register_slot_state(self, state):
        self.registered.append(state)


class TestProbeAggregationManager(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_fold_matches_reference_across_chunks_decode_prefix_and_slot_reuse(self):
        manager = _new_manager()
        a, b = _Sequence(_FULL_SPECS, _tokens(23)), _Sequence(_FULL_SPECS, _tokens(16))
        for chunks in (
            [_Chunk(a, slot=1, prefix=0, length=10), _Chunk(b, slot=2, prefix=0, length=8)],
            [_Chunk(a, slot=1, prefix=10, length=2), _Chunk(b, slot=2, prefix=8, length=3)],
            *[[_Chunk(a, slot=1, prefix=12 + s, length=1), _Chunk(b, slot=2, prefix=11 + s, length=1)] for s in range(4)],
        ):
            _assert_folded(self, chunks, _run_output(manager, chunks))
        # Prefix reuse into fresh slot (c) and busy slot (e), plus cold reuse of a's slot (d).
        c, e, d = a.sharing(8, _tokens(8)), b.sharing(8, _tokens(9)), _Sequence(_FULL_SPECS, _tokens(6))
        hit_chunks = [
            _Chunk(c, slot=3, prefix=8, length=7, prefix_hit=True),
            _Chunk(e, slot=2, prefix=8, length=9, prefix_hit=True),
            _Chunk(d, slot=1, prefix=0, length=6),
        ]
        _assert_folded(self, hit_chunks, _run_output(manager, hit_chunks))
        _assert_folded(self, [_Chunk(c, slot=3, prefix=15, length=1)], _run_output(manager, [_Chunk(c, slot=3, prefix=15, length=1)]))

    def test_open_span_rows_after_extend_and_decode(self):
        """Span patterns: each extend and decode reports the score of the span
        each request has open, the same as one fold over its tokens; decode carries it
        through the CUDA graph."""
        import goodfire_inference

        patterns = {"opening": [20, 21], "closing": [22, 21]}
        specs = (
            {"kind": "meanmax", "window_size": 1, "span_patterns": patterns},
            {"kind": "meanmax", "window_size": 4, "span_patterns": patterns},
        )
        manager = _new_manager(specs)
        tokens = [3, 5, 20, 21] + _tokens(12)  # the span never closes
        seq = _Sequence(specs, tokens)
        probe_set = _probe_set(specs)

        def want_open(through: int) -> torch.Tensor:
            ids = torch.tensor(tokens[:through], device="cuda")
            cu = torch.tensor([0, through], dtype=torch.int32, device="cuda")
            _, state, _ = goodfire_inference.probe_fold_prefill(
                probe_set, seq.scores[:through].contiguous(), ids, cu
            )
            return goodfire_inference.probe_score_open_spans(probe_set, state)

        steps = [_Chunk(seq, slot=1, prefix=0, length=10)]
        steps += [_Chunk(seq, slot=1, prefix=p, length=1) for p in range(10, 16)]
        for chunk in steps:
            out = _run_output(manager, [chunk])
            rows = seq.expected[chunk.prefix : chunk.prefix + chunk.length]
            torch.testing.assert_close(
                out.probe_aggregated.cpu().double(), rows, rtol=2e-4, atol=2e-5, equal_nan=True
            )
            torch.testing.assert_close(
                out.probe_open_rows, want_open(chunk.prefix + chunk.length), rtol=2e-4, atol=2e-5
            )
            self.assertTrue(bool(out.probe_open_rows.isfinite().all()))

    def test_verify_reads_the_open_span_at_the_length_budget(self):
        """A verify run accepted past a request's length budget (fold_caps) reads the
        open span where the budget ends; the fold itself still advances by the
        committed rows. Eager and CUDA-graph verifies agree."""
        import goodfire_inference

        patterns = {"opening": [20, 21], "closing": [22, 21]}
        specs = (
            {"kind": "meanmax", "window_size": 1, "span_patterns": patterns},
            {"kind": "meanmax", "window_size": 4, "span_patterns": patterns},
        )
        probe_set = _probe_set(specs)
        tokens = [3, 5, 20, 21] + _tokens(20)  # the span never closes
        for graphs in (False, True):
            manager = _new_manager(specs, use_cuda_graph=graphs)
            seq = _Sequence(specs, tokens)

            def want_open(through: int) -> torch.Tensor:
                ids = torch.tensor(tokens[:through], device="cuda")
                cu = torch.tensor([0, through], dtype=torch.int32, device="cuda")
                _, state, _ = goodfire_inference.probe_fold_prefill(
                    probe_set, seq.scores[:through].contiguous(), ids, cu
                )
                return goodfire_inference.probe_score_open_spans(probe_set, state)

            _run_output(manager, [_Chunk(seq, slot=1, prefix=0, length=10)])
            stride, prefix = 4, 10
            for cap, commit, want_at in ((12, 4, 12), (None, 4, 18), (30, 3, 21)):
                table = _req_to_token_table()
                out = LogitsProcessorOutput(
                    next_token_logits=None,
                    probe_scores=seq.scores[prefix : prefix + stride].contiguous(),
                )
                manager.process_chain_verify(
                    out,
                    req_pool_indices=torch.tensor([1], device="cuda"),
                    prefix_lens=torch.tensor([prefix], device="cuda"),
                    verify_tokens=torch.tensor([tokens[prefix : prefix + stride]], device="cuda"),
                    verify_slots=table[1, prefix : prefix + stride].unsqueeze(0).to(torch.int64).clone(),
                    commit_lens=torch.tensor([commit], device="cuda", dtype=torch.int32),
                    dp_attention=False,
                    fold_caps=None if cap is None else [cap],
                )
                with self.subTest(graphs=graphs, cap=cap):
                    torch.testing.assert_close(
                        out.probe_aggregated[:commit].cpu().double(),
                        seq.expected[prefix : prefix + commit],
                        rtol=2e-4, atol=2e-5, equal_nan=True,
                    )
                    torch.testing.assert_close(
                        out.probe_open_rows, want_open(want_at), rtol=2e-4, atol=2e-5
                    )
                prefix += commit

    _VERIFY_SETUP = """
        req_to_token = torch.arange(4, 4 + 4 * 16, dtype=torch.int32, device="cuda").view(4, 16)
        manager = new_manager(req_to_token, page_size=4)
        def verify(prefix, stride, commit):
            manager.process_chain_verify(
                LogitsProcessorOutput(next_token_logits=None, probe_scores=torch.randn(stride, 1, device="cuda")),
                req_pool_indices=torch.tensor([1], device="cuda"),
                prefix_lens=torch.tensor([prefix], device="cuda"),
                verify_tokens=torch.zeros((1, stride), device="cuda", dtype=torch.int64),
                verify_slots=req_to_token[1, prefix : prefix + stride].unsqueeze(0).clone(),
                commit_lens=torch.tensor([commit], device="cuda", dtype=torch.int32),
                dp_attention=False,
            )
            torch.cuda.synchronize()
        extend(manager, req_to_token, 1, [0] * 3, 0)
        extend(manager, req_to_token, 1, [0] * 5, 3)
        print("valid steps ok", flush=True)
    """

    def test_verify_slot_advances_by_fold_lens_and_bounds_checked(self):
        proc = _assert_trips(
            self, self._VERIFY_SETUP,
            'verify(5, 4, 2)\nverify(7, 4, 3)\nprint("verify continuation ok", flush=True)\nextend(manager, req_to_token, 1, [0] * 12, 11)\n',
        )
        self.assertIn("verify continuation ok", proc.stdout, proc.stderr)
        for bad in (5, 0):
            with self.subTest(commit_len=bad):
                _assert_trips(self, self._VERIFY_SETUP, f"verify(5, 4, {bad})")

    def test_chain_verify_folds_committed_rows_and_dp_padding(self):
        stride = 8
        steps = [(1, 8, 3), (8, 2, 5), (3, 1, 8), (8, 8, 1)]
        prefill = {"a": 5, "b": 3, "c": 8}
        names = ("a", "b", "c")
        seqs = {n: _Sequence(_FULL_SPECS, _tokens(prefill[n] + sum(s[i] for s in steps), i)) for i, n in enumerate(names)}
        slots = {"a": 1, "b": 2, "c": 4}
        manager = _new_manager()
        init = [_Chunk(seqs[n], slot=slots[n], prefix=0, length=prefill[n]) for n in names]
        _assert_folded(self, init, _run_output(manager, init))
        # Non-DP padding is refused before anything folds.
        unpadded = [_Block(seqs[n], slot=slots[n], prefix=prefill[n], commit=1, rejected=[3] * (stride - 1)) for n in names]
        with self.assertRaisesRegex(RuntimeError, "only DP attention"):
            _run_verify(manager, unpadded, stride=stride, padding_rows=2, dp_attention=False)
        prefix = dict(prefill)
        for step_idx, commits in enumerate(steps):
            blocks = [
                _Block(seqs[n], slot=slots[n], prefix=prefix[n], commit=c, rejected=[7, 9, 3, 50000, 7, 1, 2][: stride - c])
                for n, c in zip(names, commits)
            ]
            pad = 5 if step_idx == len(steps) - 1 else 0
            res = _run_verify(manager, blocks, stride=stride, padding_rows=pad, dp_attention=pad > 0)
            for i, b in enumerate(blocks):
                torch.testing.assert_close(
                    res[i * stride : i * stride + b.commit].cpu().double(),
                    b.seq.expected[b.prefix : b.prefix + b.commit],
                    rtol=2e-4, atol=2e-5,
                )
                prefix[names[i]] += b.commit

    def test_forward_modes_and_no_alias(self):
        manager = _new_manager(pool_size=4, page_size=1)
        seq = _Sequence(_FULL_SPECS, _tokens(4))
        chunks = [_Chunk(seq, slot=1, prefix=0, length=4)]
        idle_out = LogitsProcessorOutput(next_token_logits=None)
        manager.process(idle_out, SimpleNamespace(forward_mode=ForwardMode.IDLE))
        self.assertIsNone(idle_out.probe_aggregated)
        missing = _extend_batch(chunks)
        missing.probe_prefix_hits = None
        with self.assertRaisesRegex(RuntimeError, "probe prefix hit"):
            manager.process(LogitsProcessorOutput(next_token_logits=None, probe_scores=_packed_scores(chunks)), missing)
        with self.assertRaisesRegex(RuntimeError, "no probe scores"):
            manager.process(LogitsProcessorOutput(next_token_logits=None), _extend_batch(chunks))
        # Fold output must never alias graph-stable probe_scores buffer.
        m1_specs = (_MAX1, _MAX1)
        m1_mgr = _new_manager(m1_specs, pool_size=4)
        m1_chunks = [_Chunk(_Sequence(m1_specs, [1, 2, 3, 4, 5]), slot=1, prefix=0, length=5)]
        out = LogitsProcessorOutput(next_token_logits=None, probe_scores=_packed_scores(m1_chunks))
        m1_mgr.process(out, _extend_batch(m1_chunks))
        self.assertNotEqual(out.probe_aggregated.data_ptr(), out.probe_scores.data_ptr())
        torch.testing.assert_close(out.probe_aggregated, out.probe_scores.cummax(dim=0).values)


class TestProbeCheckpointsAndGather(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_prefix_gather_after_decode_verify_and_pool_reassignment(self):
        manager = _new_manager(pool_size=8, page_size=4)
        # 1. Decode rows stored at KV slots are gathered on follow-up prefix hit.
        a = _Sequence(_FULL_SPECS, _tokens(18))
        _assert_folded(self, [_Chunk(a, slot=1, prefix=0, length=12)], _run_output(manager, [_Chunk(a, slot=1, prefix=0, length=12)]))
        for p in range(12, 17):
            _assert_folded(self, [_Chunk(a, slot=1, prefix=p, length=1)], _run_output(manager, [_Chunk(a, slot=1, prefix=p, length=1)]))
        b = a.sharing(16, _tokens(5))
        _assert_folded(self, [_Chunk(b, slot=2, prefix=16, length=5, prefix_hit=True)], _run_output(manager, [_Chunk(b, slot=2, prefix=16, length=5, prefix_hit=True)]))

        # 2. Chain verify stores only committed rows and honors pre-verify slots after pool-row move.
        c, other = _Sequence(_FULL_SPECS, _tokens(16, seed=1)), _Sequence(_FULL_SPECS, _tokens(16, seed=2))
        _assert_folded(self, [_Chunk(c, slot=3, prefix=0, length=5)], _run_output(manager, [_Chunk(c, slot=3, prefix=0, length=5)]))
        block = _Block(c, slot=3, prefix=5, commit=3, rejected=[7, 9, 3, 50000, 7])
        _run_verify(manager, [block], stride=8, reassign=lambda: _map_positions([(3, other)]))
        self.assertEqual(manager.slot_scores._token_ids[c.kv_slots[5:8]].tolist(), c.tokens[5:8])
        self.assertEqual(manager.slot_scores._token_ids[c.kv_slots[8:13]].tolist(), [-1] * 5)
        self.assertEqual(manager.slot_scores._token_ids[other.kv_slots].tolist(), [-1] * 16)
        d = c.sharing(8, _tokens(4))
        _assert_folded(self, [_Chunk(d, slot=4, prefix=8, length=4, prefix_hit=True)], _run_output(manager, [_Chunk(d, slot=4, prefix=8, length=4, prefix_hit=True)]))

    def test_prefix_gather_of_another_prefix_trips_device_assert(self):
        setup = """
            req_to_token = torch.arange(1, 1 + 4 * 16, dtype=torch.int32, device="cuda").view(4, 16)
            manager = new_manager(req_to_token, page_size=1)
            extend(manager, req_to_token, 1, [5, 6, 7, 8], 0)
            req_to_token[2, :3] = req_to_token[1, :3]
            extend(manager, req_to_token, 2, [5, 6, 7, 9], 3, prefix_hit=True)
            print("valid steps ok", flush=True)
        """
        _assert_trips(self, setup, "req_to_token[3, :3] = req_to_token[1, :3]\nextend(manager, req_to_token, 3, [5, 6, 4, 9], 3, prefix_hit=True)\n")

    def _meanmax_manager(self, *, seed: int, page_size: int = 16, cols: int = 64, extra_probes=(), **kwargs):
        import goodfire_inference

        dev, g = torch.device("cuda"), torch.Generator().manual_seed(seed)
        d_model = 32 if extra_probes else 16
        mm = goodfire_inference.Probe.from_checkpoint(
            {"weight": torch.randn(2, d_model, generator=g) * 0.2, "bias": torch.randn(2, generator=g) * 0.1, "aggregation": {"type": "meanmax", "window": 4, "reset": "never"}},
            dev,
        )
        ps = goodfire_inference.ProbeSet([mm, *extra_probes])
        req_to_token = torch.arange(page_size, page_size + 4 * cols, dtype=torch.int32, device=dev).view(4, cols)
        mgr = ProbeAggregationManager(
            probe_set=ps, pool_size=4, device=dev, req_to_token=req_to_token, kv_token_capacity=512, page_size=page_size, **kwargs
        )
        return ps, req_to_token, mgr, g, dev

    def test_mixed_probe_set_straddling_checkpoint_and_output_only_reuse(self):
        """Mixed ProbeSet (MeanMax + span Covariance) matches one-shot reference across
        warm_up, straddling checkpoint resume, output-only prefix hit, and decode."""
        import goodfire_inference

        dev, d_model, g_cov = torch.device("cuda"), 32, torch.Generator().manual_seed(654)
        opening, closing = [20, 21, 22], [23, 24]
        cov = goodfire_inference.Probe.from_checkpoint(
            {
                "weight": torch.randn(16, d_model, generator=g_cov) * 0.2,
                "bias": torch.randn(16, generator=g_cov) * 0.1,
                "aggregation": {
                    "type": "covariance",
                    "readout": torch.randn(2, 8, 8, generator=g_cov) * 0.2,
                    "bias": torch.randn(2, generator=g_cov) * 0.1,
                    "positive": [1],
                    "span_patterns": {"opening": opening, "closing": closing},
                },
            },
            dev,
        )
        ps, req_to_token, manager, g, _ = self._meanmax_manager(seed=655, page_size=64, cols=128, extra_probes=(cov,))
        manager.warm_up(chunked_prefill_size=128, max_prefill_tokens=128, max_decode_batch=4, verify=True)

        n = 80
        hidden = torch.randn(n, d_model, generator=g).to(dev)
        ids_list = [int(x) for x in torch.randint(0, 15, (n,), generator=g).tolist()]
        ids_list[2:5], ids_list[8:10] = opening, closing
        ids_list[50:53], ids_list[70:72] = opening, closing  # straddles page 64
        ids = torch.tensor(ids_list, dtype=torch.int64, device=dev)
        want, _, _ = goodfire_inference.probe_fwd_prefill(ps, hidden, ids, torch.tensor([0, n], dtype=torch.int32, device=dev))
        proj = goodfire_inference.score_linear_probe(hidden, ps.weight, ps.bias)

        def _extend_and_decode(slot, prefix, hit):
            out = LogitsProcessorOutput(next_token_logits=None, probe_scores=proj[prefix:76])
            manager.process(out, _single_extend(req_to_token, slot, prefix, 76 - prefix, ids, hit))
            parts = [out.probe_aggregated.clone()]
            for pos in range(76, n):
                d_out = LogitsProcessorOutput(next_token_logits=None, probe_scores=proj[pos : pos + 1])
                manager.process(d_out, _single_decode(req_to_token, slot, pos, ids))
                parts.append(d_out.probe_aggregated.clone())
            return out, torch.cat(parts, dim=0)

        _, cold_rows = _extend_and_decode(1, 0, None)
        torch.testing.assert_close(cold_rows, want, equal_nan=True, rtol=1e-4, atol=1e-4)
        req_to_token[2, :64] = req_to_token[1, :64]
        hit_out, hit_rows = _extend_and_decode(
            2, 64, ProbePrefixHit(length=64, last_token_id=ids_list[63], gather_token_ids=torch.tensor(ids_list[:64], dtype=torch.int64))
        )
        self.assertEqual(hit_out.probe_prefix_scores.lens, [64])
        torch.testing.assert_close(hit_out.probe_prefix_scores.aggregated, want[:64], equal_nan=True, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(hit_rows, want[64:], equal_nan=True, rtol=1e-4, atol=1e-4)
        # Output-only prefix hit skips prompt gather.
        req_to_token[3, :64] = req_to_token[1, :64]
        out_only = LogitsProcessorOutput(next_token_logits=None, probe_scores=proj[64:76])
        manager.process(out_only, _single_extend(req_to_token, 3, 64, 12, ids, ProbePrefixHit(length=64, last_token_id=ids_list[63], gather_token_ids=None)))
        self.assertIsNone(out_only.probe_prefix_scores)
        torch.testing.assert_close(out_only.probe_aggregated, want[64:76], equal_nan=True, rtol=1e-4, atol=1e-4)

    def test_pure_attention_zero_sync_and_cuda_graph_decode(self):
        import goodfire_inference

        ps, req_to_token, manager, g, dev = self._meanmax_manager(seed=17)
        manager.warm_up(chunked_prefill_size=32, max_prefill_tokens=32, max_decode_batch=2, verify=True)

        hidden = torch.randn(36, 16, generator=g).to(dev)
        ids = torch.arange(100, 136, dtype=torch.int64, device=dev)
        want, _, _ = goodfire_inference.probe_fwd_prefill(ps, hidden, ids, torch.tensor([0, 36], dtype=torch.int32, device=dev))
        proj = goodfire_inference.score_linear_probe(hidden, ps.weight, ps.bias)
        manager.process(LogitsProcessorOutput(next_token_logits=None, probe_scores=proj[:30]), _single_extend(req_to_token, 1, 0, 30, ids))
        # Zero-host-sync decode across non-crossing (30->31), crossing (31->32), and post-crossing (32->33).
        for pos in (30, 31, 32):
            out_dec = LogitsProcessorOutput(next_token_logits=None, probe_scores=proj[pos : pos + 1])
            batch = _single_decode(req_to_token, 1, pos, ids)
            torch.cuda.set_sync_debug_mode("error")
            try:
                manager.process(out_dec, batch)
            finally:
                torch.cuda.set_sync_debug_mode("default")

        # CUDA graph capture and replay of boundary-crossing decode step (pos 31 -> 32).
        manager.process(LogitsProcessorOutput(next_token_logits=None, probe_scores=proj[:31]), _single_extend(req_to_token, 1, 0, 31, ids))
        g_scores = proj[31:32].clone()
        g_out = LogitsProcessorOutput(next_token_logits=None, probe_scores=g_scores)
        g_batch = _single_decode(req_to_token, 1, 31, ids)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            manager.process(g_out, g_batch)
        manager.process(LogitsProcessorOutput(next_token_logits=None, probe_scores=proj[:31]), _single_extend(req_to_token, 1, 0, 31, ids))
        g_out.probe_aggregated.zero_()
        g_scores.copy_(proj[31:32])
        graph.replay()
        torch.testing.assert_close(g_out.probe_aggregated, want[31:32], rtol=1e-4, atol=1e-4)

    def test_hybrid_ssm_mamba_pool_wiring_and_extra_buffer_checkpoints(self):
        """Hybrid-SSM mode registers ProbeCheckpointPool with MambaPool, tracks
        extra-buffer boundaries on extend/decode, and resumes via get_mamba_indices."""
        import goodfire_inference

        mamba_pool = _DummyMambaPool(size=8)
        mamba_slot_map = torch.tensor([0, 3, 5, 6], dtype=torch.int64, device="cuda")
        ps, req_to_token, manager, g, dev = self._meanmax_manager(
            seed=99,
            mamba_pool=mamba_pool,
            get_mamba_indices=lambda req_slots: mamba_slot_map.index_select(0, req_slots),
            enable_mamba_extra_buffer=True,
        )
        self.assertEqual(mamba_pool.registered, [manager.checkpoint_pool])
        hidden = torch.randn(20, 16, generator=g).to(dev)
        ids = torch.arange(200, 220, dtype=torch.int64, device=dev)
        want, _, _ = goodfire_inference.probe_fwd_prefill(ps, hidden, ids, torch.tensor([0, 20], dtype=torch.int32, device=dev))
        proj = goodfire_inference.score_linear_probe(hidden, ps.weight, ps.bias)
        manager.process(
            LogitsProcessorOutput(next_token_logits=None, probe_scores=proj[:18]),
            _single_extend(
                req_to_token, 1, 0, 18, ids,
                probe_mamba_ckpt_boundaries=[16],
                probe_mamba_track_indices=torch.tensor([5], dtype=torch.int64, device=dev),
            ),
        )
        req_to_token[2, :16] = req_to_token[1, :16]
        out_hit = LogitsProcessorOutput(next_token_logits=None, probe_scores=proj[16:20])
        manager.process(
            out_hit,
            _single_extend(req_to_token, 2, 16, 4, ids, ProbePrefixHit(length=16, last_token_id=int(ids[15]), gather_token_ids=ids[:16].cpu())),
        )
        torch.testing.assert_close(out_hit.probe_prefix_scores.aggregated, want[:16], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(out_hit.probe_aggregated, want[16:20], rtol=1e-4, atol=1e-4)

    def test_pure_attention_8k_extend_with_checkpoints_zero_sync(self):
        """Pure-attention (page_size=64) 8K-token multi-request extend exporting
        128 checkpoints + prefix-hit resume run with zero host sync."""
        import goodfire_inference

        page_size, n_reqs, req_len = 64, 4, 2048
        total_tokens = n_reqs * req_len  # 8192 tokens -> 128 checkpoints
        dev = torch.device("cuda")
        g = torch.Generator().manual_seed(2026)
        probe = goodfire_inference.Probe.from_checkpoint(
            {
                "weight": torch.randn(2, 16, generator=g) * 0.2,
                "bias": torch.randn(2, generator=g) * 0.1,
                "aggregation": {"type": "meanmax", "window": 4, "reset": "never"},
            },
            dev,
        )
        ps = goodfire_inference.ProbeSet([probe])
        # Reserve pool_size=12 (slots 1..4 warmup, 5..8 timed 8K extend, 9..10 prefix hits).
        # KV capacity covers warmup + timed + prefix-hit tails on distinct pages.
        kv_cap = 32768
        req_to_token = torch.zeros((12, req_len + 128), dtype=torch.int32, device=dev)
        next_slot = page_size
        for slot in range(1, 12):
            req_to_token[slot] = torch.arange(
                next_slot, next_slot + req_len + 128, dtype=torch.int32, device=dev
            )
            next_slot += req_len + 128
        manager = ProbeAggregationManager(
            probe_set=ps,
            pool_size=12,
            kv_token_capacity=kv_cap,
            req_to_token=req_to_token,
            device=dev,
            page_size=page_size,
        )
        manager.warm_up(
            chunked_prefill_size=total_tokens,
            max_prefill_tokens=total_tokens,
            max_decode_batch=8,
            verify=False,
        )

        hidden = torch.randn(total_tokens, 16, generator=g).to(dev)
        proj = goodfire_inference.score_linear_probe(hidden, ps.weight, ps.bias)
        ids = torch.randint(1, 50000, (total_tokens,), generator=g, dtype=torch.int64).to(dev)

        def _make_multi_extend(slots, prefixes, lengths, hits):
            loc = torch.cat(
                [req_to_token[s, p : p + l].long() for s, p, l in zip(slots, prefixes, lengths)]
            )
            tok = torch.cat(
                [ids[i * req_len + p : i * req_len + p + l] for i, (p, l) in enumerate(zip(prefixes, lengths))]
            )
            return _make_extend(slots, prefixes, lengths, hits, loc, tok)

        # 1 warmup call to compile Triton kernels and populate CachingHostAllocator.
        warm_batch = _make_multi_extend([1, 2, 3, 4], [0] * n_reqs, [req_len] * n_reqs, [None] * n_reqs)
        manager.process(LogitsProcessorOutput(next_token_logits=None, probe_scores=proj), warm_batch)
        torch.cuda.synchronize()

        # Timed 8K-token multi-request extend (128 checkpoints) under sync-error mode.
        ext_batch = _make_multi_extend([5, 6, 7, 8], [0] * n_reqs, [req_len] * n_reqs, [None] * n_reqs)
        ext_out = LogitsProcessorOutput(next_token_logits=None, probe_scores=proj)
        torch.cuda.set_sync_debug_mode("error")
        try:
            manager.process(ext_out, ext_batch)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()

        # Verify folded outputs match reference and all 128 checkpoints were stored.
        cu_ref = torch.arange(0, total_tokens + 1, req_len, dtype=torch.int32, device=dev)
        want, _, _ = goodfire_inference.probe_fwd_prefill(ps, hidden, ids, cu_ref)
        torch.testing.assert_close(ext_out.probe_aggregated, want, rtol=1e-4, atol=1e-4)
        for i, slot in enumerate((5, 6, 7, 8)):
            last_page = int(req_to_token[slot, req_len - 1].item()) // page_size
            self.assertEqual(
                manager.checkpoint_pool._guards[last_page].tolist(),
                [req_len, int(ids[(i + 1) * req_len - 1].item())],
            )

        # Prefix-hit resume (checkpoint load + prompt gather + new checkpoint write) under sync-error mode.
        hit_len, tail_len = 1024, 128
        for dst_slot, src_slot in ((9, 5), (10, 6)):
            req_to_token[dst_slot, :hit_len] = req_to_token[src_slot, :hit_len]
        hit_ids_cpu = [ids[i * req_len : i * req_len + hit_len].cpu() for i in range(2)]
        hits = [
            ProbePrefixHit(
                length=hit_len,
                last_token_id=int(hit_ids_cpu[i][-1].item()),
                gather_token_ids=hit_ids_cpu[i],
            )
            for i in range(2)
        ]
        hit_batch = _make_multi_extend([9, 10], [hit_len, hit_len], [tail_len, tail_len], hits)
        hit_scores = torch.cat(
            [proj[i * req_len + hit_len : i * req_len + hit_len + tail_len] for i in range(2)]
        )
        hit_out = LogitsProcessorOutput(next_token_logits=None, probe_scores=hit_scores)
        torch.cuda.set_sync_debug_mode("error")
        try:
            manager.process(hit_out, hit_batch)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()

        want_gather = torch.cat([want[i * req_len : i * req_len + hit_len] for i in range(2)])
        want_tail = torch.cat([want[i * req_len + hit_len : i * req_len + hit_len + tail_len] for i in range(2)])
        torch.testing.assert_close(hit_out.probe_prefix_scores.aggregated, want_gather, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(hit_out.probe_aggregated, want_tail, rtol=1e-4, atol=1e-4)

        # GPU [1, P] masked-max prompt reduction (prefix hit + extend) under sync-error mode.
        red_batch = _make_multi_extend([9, 10], [hit_len, hit_len], [tail_len, tail_len], hits)
        red_batch.probe_prompt_reduce_lens = [hit_len + tail_len, hit_len + tail_len]
        red_out = LogitsProcessorOutput(next_token_logits=None, probe_scores=hit_scores)
        torch.cuda.set_sync_debug_mode("error")
        try:
            manager.process(red_out, red_batch)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()
        self.assertEqual(tuple(red_out.probe_prefix_scores.aggregated.shape), (2, 2))
        self.assertEqual(red_out.probe_prefix_scores.reduced_prompt_counts, [hit_len, hit_len])
        self.assertEqual(tuple(red_out.probe_aggregated.shape), (2, 2))
        self.assertEqual(red_out.probe_extend_reduced_prompt_counts, [tail_len, tail_len])
        for i in range(2):
            torch.testing.assert_close(
                red_out.probe_prefix_scores.aggregated[i : i + 1],
                want[i * req_len : i * req_len + hit_len].amax(dim=0, keepdim=True),
                rtol=1e-4,
                atol=1e-4,
            )
            torch.testing.assert_close(
                red_out.probe_aggregated[i : i + 1],
                want[i * req_len + hit_len : i * req_len + hit_len + tail_len].amax(dim=0, keepdim=True),
                rtol=1e-4,
                atol=1e-4,
            )

    def _assert_mixed_states_bit_exact(self, actual: torch.Tensor, expected: torch.Tensor):
        """Compare mixed (MeanMax + Covariance) state rows bit-for-bit across all
        live columns; covariance skips writing its D*D sums matrix when count == 0."""
        # MeanMax (2 outputs, window=4): cols [0, 11).
        # Covariance (D=8, S=16, open=2, close=2): sums [11, 75), count [75], kept [76, 93).
        torch.testing.assert_close(actual[:, :11], expected[:, :11], atol=0.0, rtol=0.0, equal_nan=True)
        torch.testing.assert_close(actual[:, 75:], expected[:, 75:], atol=0.0, rtol=0.0, equal_nan=True)
        active_span = expected[:, 75] != 0.0
        if bool(active_span.any()):
            torch.testing.assert_close(
                actual[active_span, 11:75], expected[active_span, 11:75],
                atol=0.0, rtol=0.0, equal_nan=True,
            )

    def _mixed_probe_set(self, seed: int = 707):
        import goodfire_inference

        dev, d_model = torch.device("cuda"), 32
        g = torch.Generator().manual_seed(seed)
        opening, closing = [20, 21], [22, 23]
        mm = goodfire_inference.Probe.from_checkpoint(
            {
                "weight": torch.randn(2, d_model, generator=g) * 0.2,
                "bias": torch.randn(2, generator=g) * 0.1,
                "aggregation": {"type": "meanmax", "window": 4, "reset": "never"},
            },
            dev,
        )
        cov = goodfire_inference.Probe.from_checkpoint(
            {
                "weight": torch.randn(16, d_model, generator=g) * 0.2,
                "bias": torch.randn(16, generator=g) * 0.1,
                "aggregation": {
                    "type": "covariance",
                    "readout": torch.randn(2, 8, 8, generator=g) * 0.2,
                    "bias": torch.randn(2, generator=g) * 0.1,
                    "positive": [1],
                    "span_patterns": {"opening": opening, "closing": closing},
                },
            },
            dev,
        )
        return goodfire_inference.ProbeSet([mm, cov]), opening, closing, g, dev

    def test_verify_cuda_graph_bit_exact_parity_and_discard_row_isolation(self):
        """Dedicated verify CUDA graph matches eager bit-for-bit (atol=0, rtol=0,
        equal_nan=True) across pure-attention and hybrid-SSM modes, including
        active_B=1 with req_pool_idx=0 padded to B_bucket=4, shrinking batches,
        checkpoints, multi-step replay, and overlap-safe cloned outputs."""
        ps, opening, closing, g, dev = self._mixed_probe_set(seed=801)
        page_size, stride, pool_size, cols = 16, 7, 6, 96

        for hybrid in (False, True):
            with self.subTest(hybrid=hybrid):
                req_to_token = torch.arange(
                    page_size, page_size + pool_size * cols, dtype=torch.int32, device=dev
                ).view(pool_size, cols)
                mamba_kwargs = {}
                if hybrid:
                    mamba_pool_e, mamba_pool_g = _DummyMambaPool(size=16), _DummyMambaPool(size=16)
                    mamba_map = torch.arange(1, pool_size + 1, dtype=torch.int64, device=dev)
                    mamba_kwargs_e = {
                        "mamba_pool": mamba_pool_e,
                        "get_mamba_indices": lambda idx, m=mamba_map: m.index_select(0, idx),
                        "enable_mamba_extra_buffer": True,
                    }
                    mamba_kwargs_g = {
                        "mamba_pool": mamba_pool_g,
                        "get_mamba_indices": lambda idx, m=mamba_map: m.index_select(0, idx),
                        "enable_mamba_extra_buffer": True,
                    }
                else:
                    mamba_kwargs_e = mamba_kwargs_g = mamba_kwargs

                mgr_eager = ProbeAggregationManager(
                    probe_set=ps, pool_size=pool_size, kv_token_capacity=1024,
                    req_to_token=req_to_token, device=dev, page_size=page_size,
                    use_cuda_graph=False, **mamba_kwargs_e,
                )
                mgr_cg = ProbeAggregationManager(
                    probe_set=ps, pool_size=pool_size, kv_token_capacity=1024,
                    req_to_token=req_to_token, device=dev, page_size=page_size, **mamba_kwargs_g,
                )
                # Pre-capture B_bucket=4 via warm_up() so even step 0 replays zero-sync.
                mgr_cg._graph_buckets = (4, 8, 16, 32, 64)
                mgr_eager.warm_up(
                    chunked_prefill_size=64, max_prefill_tokens=64,
                    max_decode_batch=4, verify=True, verify_strides=(stride,),
                )
                mgr_cg.warm_up(
                    chunked_prefill_size=64, max_prefill_tokens=64,
                    max_decode_batch=4, verify=True, verify_strides=(stride,),
                )
                self.assertEqual(len(mgr_eager._verify_graphs), 0)
                self.assertEqual(len(mgr_cg._verify_graphs), 1)

                # Seed active slots including req_pool_idx=0 with distinct initial prefixes.
                init_lens = [12, 14, 10, 15]
                seq_scores = {}
                seq_tokens = {}
                for slot, init_len in enumerate(init_lens):
                    s = torch.randn(cols, ps.intermediate_width, generator=g).to(dev)
                    t = [int(x) for x in torch.randint(1, 18, (cols,), generator=g).tolist()]
                    t[2:4], t[6:8] = opening, closing
                    t[14:16], t[20:22] = opening, closing
                    seq_scores[slot] = s
                    seq_tokens[slot] = torch.tensor(t, dtype=torch.int64, device=dev)
                    for mgr in (mgr_eager, mgr_cg):
                        out = LogitsProcessorOutput(next_token_logits=None, probe_scores=s[:init_len])
                        mgr.process(out, _single_extend(req_to_token, slot, 0, init_len, seq_tokens[slot]))

                # Multi-step schedule:
                # 1) active_B=1 with req_pool_idx=0 padded to B_bucket=4 (captures graph, crosses ckpt)
                # 2) active_B=4 full bucket (all 4 slots advance & cross checkpoints)
                # 3) active_B=3 shrinking inside B_bucket=4 (tail slot 3 must stay untouched!)
                # 4) active_B=1 with req_pool_idx=0 again (replays under sync-error mode)
                prefixes = list(init_lens)
                schedule = [
                    ([0], [5], [10], [3]),
                    ([0, 1, 2, 3], [6, 4, 7, 3], [11, 12, 13, 14], [2, 1, 5, 0]),
                    ([0, 1, 2], [4, 5, 6], [11, 12, 13], [-1, 3, -1]),
                    ([0], [3], [15], [1]),
                ]
                prev_cg_out = None
                prev_cg_snapshot = None

                for step_i, (active_slots, commits, track_idx, track_steps) in enumerate(schedule):
                    scores_in = torch.cat(
                        [seq_scores[s][prefixes[s] : prefixes[s] + stride] for s in active_slots]
                    )
                    verify_tokens = torch.stack(
                        [seq_tokens[s][prefixes[s] : prefixes[s] + stride] for s in active_slots]
                    )
                    verify_slots = torch.stack(
                        [req_to_token[s, prefixes[s] : prefixes[s] + stride].long() for s in active_slots]
                    )
                    req_idx_t = torch.tensor(active_slots, dtype=torch.int64, device=dev)
                    pref_t = torch.tensor([prefixes[s] for s in active_slots], dtype=torch.int64, device=dev)
                    commit_t = torch.tensor(commits, dtype=torch.int32, device=dev)
                    mt_idx = torch.tensor(track_idx, dtype=torch.int64, device=dev) if hybrid else None
                    mt_steps = torch.tensor(track_steps, dtype=torch.int64, device=dev) if hybrid else None

                    out_e = LogitsProcessorOutput(next_token_logits=None, probe_scores=scores_in)
                    mgr_eager.process_chain_verify(
                        out_e, req_pool_indices=req_idx_t, prefix_lens=pref_t,
                        verify_tokens=verify_tokens, verify_slots=verify_slots,
                        commit_lens=commit_t, dp_attention=False,
                        mamba_track_indices=mt_idx, mamba_steps_to_track=mt_steps,
                    )

                    out_g = LogitsProcessorOutput(next_token_logits=None, probe_scores=scores_in)
                    torch.cuda.set_sync_debug_mode("error")
                    try:
                        mgr_cg.process_chain_verify(
                            out_g, req_pool_indices=req_idx_t, prefix_lens=pref_t,
                            verify_tokens=verify_tokens, verify_slots=verify_slots,
                            commit_lens=commit_t, dp_attention=False,
                            mamba_track_indices=mt_idx, mamba_steps_to_track=mt_steps,
                        )
                    finally:
                        torch.cuda.set_sync_debug_mode("default")

                    # Overlap safety: previous step's returned tensor was NOT clobbered.
                    if prev_cg_out is not None:
                        self.assertNotEqual(prev_cg_out.data_ptr(), out_g.probe_aggregated.data_ptr())
                        torch.testing.assert_close(prev_cg_out, prev_cg_snapshot, atol=0.0, rtol=0.0, equal_nan=True)
                    prev_cg_out = out_g.probe_aggregated
                    prev_cg_snapshot = out_g.probe_aggregated.clone()

                    # Bit-exact parity on committed rows (including NaNs from span covariance).
                    for i, c in enumerate(commits):
                        torch.testing.assert_close(
                            out_g.probe_aggregated[i * stride : i * stride + c],
                            out_e.probe_aggregated[i * stride : i * stride + c],
                            atol=0.0, rtol=0.0, equal_nan=True,
                        )
                    for s, c in zip(active_slots, commits):
                        prefixes[s] += c

                self.assertEqual(len(mgr_cg._verify_graphs), 1)
                self._assert_mixed_states_bit_exact(mgr_cg._state[:pool_size], mgr_eager._state[:pool_size])
                self.assertEqual(
                    mgr_cg._slot_lengths[:pool_size].tolist(),
                    mgr_eager._slot_lengths[:pool_size].tolist(),
                )
                self.assertEqual(mgr_cg._slot_lengths[pool_size].item(), 0)
                # DISCARD_CKPT_SLOT (0) must remain untouched; all real checkpoints match bit-for-bit.
                self.assertEqual(mgr_cg.checkpoint_pool._guards[0].tolist(), [-1, -1])
                self._assert_mixed_states_bit_exact(
                    mgr_cg.checkpoint_pool._states[1:], mgr_eager.checkpoint_pool._states[1:]
                )
                self.assertEqual(
                    mgr_cg.checkpoint_pool._guards[1:].tolist(),
                    mgr_eager.checkpoint_pool._guards[1:].tolist(),
                )
                # Active KV slot scores match bit-for-bit (excluding DISCARD_SLOT=0).
                torch.testing.assert_close(
                    mgr_cg.slot_scores._scores[1:], mgr_eager.slot_scores._scores[1:],
                    atol=0.0, rtol=0.0, equal_nan=True,
                )
                self.assertEqual(
                    mgr_cg.slot_scores._token_ids[1:].tolist(),
                    mgr_eager.slot_scores._token_ids[1:].tolist(),
                )

    def test_decode_cuda_graph_bit_exact_parity_and_discard_row_isolation(self):
        """Dedicated decode CUDA graph matches eager bit-for-bit (atol=0, rtol=0,
        equal_nan=True) across pure-attention and hybrid-SSM modes, including
        active_B=1 with req_pool_idx=0 padded to B_bucket=4, shrinking batches,
        checkpoints, multi-step replay, and overlap-safe cloned outputs."""
        ps, opening, closing, g, dev = self._mixed_probe_set(seed=802)
        page_size, pool_size, cols = 16, 6, 48

        for hybrid in (False, True):
            with self.subTest(hybrid=hybrid):
                req_to_token = torch.arange(
                    page_size, page_size + pool_size * cols, dtype=torch.int32, device=dev
                ).view(pool_size, cols)
                mamba_kwargs_e = {}
                mamba_kwargs_g = {}
                if hybrid:
                    mamba_map = torch.arange(1, pool_size + 1, dtype=torch.int64, device=dev)
                    mamba_kwargs_e = {
                        "mamba_pool": _DummyMambaPool(size=16),
                        "get_mamba_indices": lambda idx, m=mamba_map: m.index_select(0, idx),
                        "enable_mamba_extra_buffer": True,
                    }
                    mamba_kwargs_g = {
                        "mamba_pool": _DummyMambaPool(size=16),
                        "get_mamba_indices": lambda idx, m=mamba_map: m.index_select(0, idx),
                        "enable_mamba_extra_buffer": True,
                    }

                mgr_eager = ProbeAggregationManager(
                    probe_set=ps, pool_size=pool_size, kv_token_capacity=1024,
                    req_to_token=req_to_token, device=dev, page_size=page_size,
                    use_cuda_graph=False, **mamba_kwargs_e,
                )
                mgr_cg = ProbeAggregationManager(
                    probe_set=ps, pool_size=pool_size, kv_token_capacity=1024,
                    req_to_token=req_to_token, device=dev, page_size=page_size, **mamba_kwargs_g,
                )
                mgr_cg._graph_buckets = (4, 8, 16, 32, 64)
                mgr_eager.warm_up(
                    chunked_prefill_size=64, max_prefill_tokens=64,
                    max_decode_batch=4, verify=False,
                )
                mgr_cg.warm_up(
                    chunked_prefill_size=64, max_prefill_tokens=64,
                    max_decode_batch=4, verify=False,
                )
                self.assertEqual(len(mgr_eager._decode_graphs), 0)
                self.assertEqual(len(mgr_cg._decode_graphs), 1)

                init_lens = [15, 14, 15, 13]
                seq_scores, seq_tokens = {}, {}
                for slot, init_len in enumerate(init_lens):
                    s = torch.randn(cols, ps.intermediate_width, generator=g).to(dev)
                    t = [int(x) for x in torch.randint(1, 18, (cols,), generator=g).tolist()]
                    t[2:4], t[6:8] = opening, closing
                    t[13:15], t[17:19] = opening, closing
                    seq_scores[slot] = s
                    seq_tokens[slot] = torch.tensor(t, dtype=torch.int64, device=dev)
                    for mgr in (mgr_eager, mgr_cg):
                        out = LogitsProcessorOutput(next_token_logits=None, probe_scores=s[:init_len])
                        mgr.process(out, _single_extend(req_to_token, slot, 0, init_len, seq_tokens[slot]))

                pos = list(init_lens)
                schedule = [
                    ([0], [True], [10]),
                    ([0, 1, 2, 3], [False, True, True, False], [10, 11, 12, 13]),
                    ([0, 1], [True, False], [14, 11]),
                    ([0], [False], [14]),
                ]
                prev_cg_out = None
                prev_cg_snapshot = None

                for step_i, (active_slots, track_mask, track_idx) in enumerate(schedule):
                    scores_in = torch.stack([seq_scores[s][pos[s]] for s in active_slots])
                    in_ids = torch.stack([seq_tokens[s][pos[s]] for s in active_slots])
                    out_loc = torch.stack([req_to_token[s, pos[s]].long() for s in active_slots])
                    extra = {}
                    if hybrid:
                        extra = {
                            "mamba_track_mask": torch.tensor(track_mask, dtype=torch.bool, device=dev),
                            "probe_mamba_track_indices": torch.tensor(track_idx, dtype=torch.int64, device=dev),
                        }
                    batch = _make_decode(
                        active_slots, [pos[s] + 1 for s in active_slots], out_loc, in_ids, **extra
                    )
                    out_e = LogitsProcessorOutput(next_token_logits=None, probe_scores=scores_in)
                    mgr_eager.process(out_e, batch)

                    out_g = LogitsProcessorOutput(next_token_logits=None, probe_scores=scores_in)
                    torch.cuda.set_sync_debug_mode("error")
                    try:
                        mgr_cg.process(out_g, batch)
                    finally:
                        torch.cuda.set_sync_debug_mode("default")

                    if prev_cg_out is not None:
                        self.assertNotEqual(prev_cg_out.data_ptr(), out_g.probe_aggregated.data_ptr())
                        torch.testing.assert_close(prev_cg_out, prev_cg_snapshot, atol=0.0, rtol=0.0, equal_nan=True)
                    prev_cg_out = out_g.probe_aggregated
                    prev_cg_snapshot = out_g.probe_aggregated.clone()

                    torch.testing.assert_close(
                        out_g.probe_aggregated, out_e.probe_aggregated,
                        atol=0.0, rtol=0.0, equal_nan=True,
                    )
                    for s in active_slots:
                        pos[s] += 1

                self.assertEqual(len(mgr_cg._decode_graphs), 1)
                self._assert_mixed_states_bit_exact(mgr_cg._state[:pool_size], mgr_eager._state[:pool_size])
                self.assertEqual(
                    mgr_cg._slot_lengths[:pool_size].tolist(),
                    mgr_eager._slot_lengths[:pool_size].tolist(),
                )
                self.assertEqual(mgr_cg._slot_lengths[pool_size].item(), 0)
                self.assertEqual(mgr_cg.checkpoint_pool._guards[0].tolist(), [-1, -1])
                self._assert_mixed_states_bit_exact(
                    mgr_cg.checkpoint_pool._states[1:], mgr_eager.checkpoint_pool._states[1:]
                )
                self.assertEqual(
                    mgr_cg.checkpoint_pool._guards[1:].tolist(),
                    mgr_eager.checkpoint_pool._guards[1:].tolist(),
                )
                torch.testing.assert_close(
                    mgr_cg.slot_scores._scores[1:], mgr_eager.slot_scores._scores[1:],
                    atol=0.0, rtol=0.0, equal_nan=True,
                )
                self.assertEqual(
                    mgr_cg.slot_scores._token_ids[1:].tolist(),
                    mgr_eager.slot_scores._token_ids[1:].tolist(),
                )


if __name__ == "__main__":
    unittest.main(verbosity=3)
