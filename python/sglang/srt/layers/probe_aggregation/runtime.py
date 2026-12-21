# SPDX-License-Identifier: Apache-2.0
"""GPU probe fold with decoupled checkpoint-based state storage:
- ``ProbeOutputScores`` stores scalar folded scores (``output_width``) per KV slot.
- ``ProbeCheckpointPool`` stores sparse fold states mirroring ``MambaPool`` (hybrid
  SSM models) or block-aligned KV pages (pure-attention models), eliminating prefix
  fold replay on cache hits.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional

import msgspec
import torch

from sglang.srt.layers.probe_aggregation.checkpoint_pool import (
    DISCARD_CKPT_SLOT,
    ProbeCheckpointPool,
)
from sglang.srt.layers.probe_aggregation.slot_scores import (
    DISCARD_SLOT,
    ProbeOutputScores,
)

if TYPE_CHECKING:
    import goodfire_inference

    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner


_PROBE_GRAPH_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256)


@dataclass
class _FoldGraph:
    graph: torch.cuda.CUDAGraph
    bucket_b: int
    stride: int
    # Static input buffers paired with optional pad fill value for lanes [active_b:].
    inputs: dict[str, tuple[torch.Tensor, Optional[int | bool]]]
    constants: tuple[torch.Tensor, ...]
    output: torch.Tensor

    def replay(self, active_b: int, **values: Optional[torch.Tensor]) -> torch.Tensor:
        active_rows = active_b * self.stride
        for name, (buf, pad_val) in self.inputs.items():
            src = values[name]
            assert src is not None
            n = active_rows if name == "scores" else active_b
            buf[:n].copy_(src[:n] if src.shape[0] > n else src)
            if pad_val is not None and active_b < self.bucket_b:
                buf[active_b:].fill_(pad_val)
        self.graph.replay()
        return self.output[:active_rows].clone()


def fold_probe_scores_after_verify(
    model_runner: ModelRunner,
    logits_output: LogitsProcessorOutput,
    *,
    req_pool_indices: torch.Tensor,
    prefix_lens: torch.Tensor,
    verify_tokens: torch.Tensor,
    verify_slots: torch.Tensor,
    commit_lens: torch.Tensor,
    mamba_track_indices: Optional[torch.Tensor] = None,
    mamba_steps_to_track: Optional[torch.Tensor] = None,
    reqs: Optional[Sequence[Any]] = None,
) -> None:
    """Fold a chain verify's committed rows; speculative workers call it before
    publishing, which can free a finished request's pool row. ``reqs`` are the
    batch's requests, whose length budgets cap where the open span is read."""
    from sglang.srt.runtime_context import get_parallel

    manager = model_runner.probe_aggregation_manager
    if manager is None:
        return
    manager.process_chain_verify(
        logits_output,
        req_pool_indices=req_pool_indices,
        prefix_lens=prefix_lens,
        verify_tokens=verify_tokens,
        verify_slots=verify_slots,
        commit_lens=commit_lens,
        dp_attention=get_parallel().attn_dp_enabled,
        mamba_track_indices=mamba_track_indices,
        mamba_steps_to_track=mamba_steps_to_track,
        fold_caps=None if reqs is None else probe_fold_caps(reqs),
    )


# a request with no length budget
_NO_FOLD_CAP = 1 << 62


def probe_fold_caps(reqs: Sequence[Any]) -> list[int]:
    """Per request, the folded length at which its length budget ends: prompt plus
    ``max_new_tokens - 1`` output positions (the last output token is never folded).
    A verify run that accepts tokens past it reads the open span there."""
    caps = []
    for req in reqs:
        max_new = req.sampling_params.max_new_tokens
        caps.append(
            _NO_FOLD_CAP if max_new is None else len(req.origin_input_ids) + max_new - 1
        )
    return caps


class ProbePrefixScores(msgspec.Struct, frozen=True, kw_only=True):
    """Scalar prompt scores gathered from ProbeOutputScores for reused prefixes."""

    # per request of the batch: rows in ``aggregated`` (0 for none).
    lens: list[int]
    # [sum(lens), P] folded output scores of the gathered positions, request-major.
    aggregated: torch.Tensor
    # When any request reduces prompt rows on-device: logical prompt tokens
    # collapsed into the first row of each request's slice (0 = unreduced).
    reduced_prompt_counts: Optional[list[int]] = None


def _masked_amax_rows(rows: torch.Tensor) -> torch.Tensor:
    """Reduce ``[N, P]`` rows to ``[1, P]`` finite masked max (NaN if all non-finite)."""
    finite = torch.isfinite(rows)
    mx = torch.where(finite, rows, float("-inf")).amax(dim=0, keepdim=True)
    return torch.where(finite.any(dim=0, keepdim=True), mx, float("nan"))


def _strip_dp_padding(
    *, scores: torch.Tensor, forward_batch: ForwardBatch, rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scores and input ids for the batch's real rows; DP attention leaves its
    trailing padding rows on both."""
    kept = _strip_score_padding(
        scores=scores,
        rows=rows,
        dp_attention=forward_batch.global_num_tokens_cpu is not None,
        name="probe scores",
    )
    return kept, forward_batch.input_ids[:rows]


def _strip_score_padding(
    *, scores: torch.Tensor, rows: int, dp_attention: bool, name: str
) -> torch.Tensor:
    """The first ``rows`` rows; only DP attention pads past them."""
    if int(scores.shape[0]) == rows:
        return scores
    if int(scores.shape[0]) < rows or not dp_attention:
        raise RuntimeError(
            f"{name} have {scores.shape[0]} rows but the batch has {rows} "
            "(only DP attention pads the probe rows)"
        )
    return scores[:rows]


def _committed_verify_slots(
    *, verify_slots: torch.Tensor, commit_lens: torch.Tensor
) -> torch.Tensor:
    """KV slot of each strided verify row, DISCARD_SLOT past the committed ones,
    whose slots are freed or were never allocated."""
    stride = int(verify_slots.shape[1])
    offsets = torch.arange(stride, device=verify_slots.device)
    committed = offsets[None, :] < commit_lens.to(torch.int64)[:, None]
    slots = torch.where(committed, verify_slots.to(torch.int64), DISCARD_SLOT)
    return slots.reshape(-1)


class ProbeAggregationManager:
    """Per-request active fold state plus decoupled sparse checkpoint pool and
    per-KV-slot scalar output scores."""

    def __init__(
        self,
        *,
        probe_set: goodfire_inference.ProbeSet,
        pool_size: int,
        kv_token_capacity: int,
        req_to_token: torch.Tensor,
        device: torch.device | str,
        page_size: int,
        mamba_pool=None,
        mamba_ckpt_pool=None,
        get_mamba_indices: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        translate_mamba_slots: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        enable_mamba_extra_buffer: bool = False,
        use_cuda_graph: bool = True,
    ) -> None:
        self.pool_size = int(pool_size)
        # Dedicated discard row past [0, pool_size - 1] so padded CUDA-graph
        # lanes never alias active request slot 0.
        self._discard_req_idx = self.pool_size
        self.device = torch.device(device)
        self._pin_memory = self.device.type == "cuda"
        self.page_size = max(1, int(page_size))
        self._probe_set = probe_set
        self.score_width = probe_set.intermediate_width
        self.output_width = probe_set.output_width
        # Per-KV-slot scalar output scores (output_width, not intermediate_width).
        self.slot_scores = ProbeOutputScores(
            kv_token_capacity=kv_token_capacity,
            page_size=self.page_size,
            n_outputs=self.output_width,
            device=self.device,
        )
        self._req_to_token = req_to_token
        self._slot_lengths = torch.full(
            (self.pool_size + 1,), -1, dtype=torch.int64, device=self.device
        )
        self._slot_lengths[self._discard_req_idx] = 0
        self._state = probe_set.initial_state(self.pool_size + 1)
        # span probes: the end of a request scores the span it left open
        self._open_spans = bool(getattr(probe_set, "scores_open_spans", False))
        self._initial_state = probe_set.initial_state(1)
        self._use_cuda_graph = bool(use_cuda_graph)
        self._graph_buckets: tuple[int, ...] = _PROBE_GRAPH_BUCKETS
        self._graph_pool = None
        self._graph_stream: Optional[torch.cuda.Stream] = None
        self._verify_graphs: dict[tuple, _FoldGraph] = {}
        self._decode_graphs: dict[tuple, _FoldGraph] = {}

        self._is_hybrid_ssm = mamba_pool is not None
        self._get_mamba_indices = get_mamba_indices
        self._translate_mamba_slots = (
            translate_mamba_slots if translate_mamba_slots is not None else (lambda x: x)
        )
        self._enable_mamba_extra_buffer = bool(enable_mamba_extra_buffer)
        if self._is_hybrid_ssm:
            assert get_mamba_indices is not None
            int8_slots = (
                mamba_ckpt_pool.num_slots + 1 if mamba_ckpt_pool is not None else None
            )
            self.checkpoint_pool = ProbeCheckpointPool(
                num_slots=mamba_pool.size + 1,
                state_width=probe_set.state_width,
                device=self.device,
                int8_ckpt_num_slots=int8_slots,
            )
            mamba_pool.register_slot_state(self.checkpoint_pool)
            if mamba_ckpt_pool is not None:
                mamba_ckpt_pool.register_ckpt_sibling(self.checkpoint_pool)
        else:
            num_kv_pages = (int(kv_token_capacity) + self.page_size) // self.page_size + 1
            self.checkpoint_pool = ProbeCheckpointPool(
                num_slots=num_kv_pages,
                state_width=probe_set.state_width,
                device=self.device,
            )

    def warm_up(
        self,
        *,
        chunked_prefill_size: Optional[int],
        max_prefill_tokens: int,
        max_decode_batch: int,
        verify: bool = True,
        verify_strides: Sequence[int] = (),
    ) -> None:
        """Compile the fold's Triton kernels before serving via goodfire-inference
        and pre-capture decode/verify CUDA graphs when graph mode is enabled."""
        import goodfire_inference

        max_rows = max(chunked_prefill_size or 0, max_prefill_tokens)
        goodfire_inference.warm_up(
            self._probe_set,
            max_prefill_tokens=max_rows,
            max_decode_batch=max_decode_batch,
            verify=verify,
            checkpoints=True,
            input_id_dtypes=(torch.int64,),
            cu_seqlens_dtypes=(torch.int32,),
            fold_length_dtypes=(torch.int64,),
        )
        # Compile the masked checkpoint write kernel with a no-op DISCARD_CKPT_SLOT.
        zero = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.checkpoint_pool.write(
            slots=zero,
            states=self._initial_state,
            prefix_lens=zero,
            last_token_ids=zero,
        )
        self.capture_graphs(
            max_decode_batch=max_decode_batch,
            verify_strides=verify_strides,
        )

    def capture_graphs(
        self,
        *,
        max_decode_batch: int,
        verify_strides: Sequence[int] = (),
        scores_dtype: torch.dtype = torch.float32,
    ) -> None:
        """Pre-capture bucketed decode and verify CUDA graphs during startup."""
        if not self._can_use_cuda_graph() or max_decode_batch <= 0:
            return
        buckets: list[int] = []
        for b in self._graph_buckets:
            buckets.append(b)
            if b >= max_decode_batch:
                break
        has_mamba_track = self._is_hybrid_ssm and self._enable_mamba_extra_buffer
        strides = tuple(dict.fromkeys(int(s) for s in verify_strides if int(s) > 0))
        for bucket_b in buckets:
            d_key = (bucket_b, has_mamba_track, scores_dtype)
            if d_key not in self._decode_graphs:
                self._decode_graphs[d_key] = self._capture_decode_graph(
                    bucket_b, has_mamba_track, scores_dtype
                )
            for stride in strides:
                v_key = (bucket_b, stride, has_mamba_track, scores_dtype)
                if v_key not in self._verify_graphs:
                    self._verify_graphs[v_key] = self._capture_verify_graph(
                        bucket_b, stride, has_mamba_track, scores_dtype
                    )
        # Restore discard row touched by warmup so warm_up() stays side-effect-free.
        self._state[self._discard_req_idx].copy_(self._initial_state[0])

    def process(
        self,
        logits_output: LogitsProcessorOutput,
        forward_batch: ForwardBatch,
    ) -> None:
        """Fold one extend or decode forward; target verifies fold in
        process_chain_verify once their committed rows are known."""
        forward_mode = forward_batch.forward_mode
        if forward_mode.is_idle():
            return
        scores = logits_output.probe_scores
        if scores is None:
            raise RuntimeError(
                f"probe inference is installed but the {forward_mode.name} "
                "forward produced no probe scores"
            )
        prefix_scores = None
        extend_row_lens = None
        extend_reduced_counts = None
        open_rows = None
        if forward_mode.is_decode():
            aggregated = self._fold_decode(scores, forward_batch)
            if self._open_spans:
                width = self._probe_set.output_width
                aggregated, open_rows = aggregated[:, :width].contiguous(), aggregated[:, width:]
        elif forward_mode.is_extend():
            # Load O(1) prefix checkpoints into active state; gather scalar
            # prompt scores only for requests that ask for them.
            prefix_scores = self._load_prefix_checkpoints(forward_batch)
            aggregated, extend_row_lens, extend_reduced_counts = self._fold_extend(
                scores, forward_batch
            )
        else:
            raise ValueError(
                f"probe aggregation does not support {forward_mode.name} batches"
            )
        logits_output.probe_aggregated = aggregated
        logits_output.probe_prefix_scores = prefix_scores
        logits_output.probe_extend_row_lens = extend_row_lens
        logits_output.probe_extend_reduced_prompt_counts = extend_reduced_counts
        logits_output.probe_open_rows = (
            open_rows
            if open_rows is not None
            else self._open_rows(forward_batch.req_pool_indices[: forward_batch.batch_size])
        )

    def _open_rows(self, req_slots: torch.Tensor) -> Optional[torch.Tensor]:
        """``[B, P]`` score of the span each request has open after this forward,
        the row of its next token should the request end there; None when no
        probe can leave one open."""
        if not self._open_spans:
            return None
        return self._score_open_spans(self._state.index_select(0, req_slots.to(torch.int64)))

    def _score_open_spans(self, states: torch.Tensor) -> torch.Tensor:
        import goodfire_inference

        return goodfire_inference.probe_score_open_spans(self._probe_set, states)

    def _fold_extend(
        self, scores: torch.Tensor, forward_batch: ForwardBatch
    ) -> tuple[torch.Tensor, Optional[list[int]], Optional[list[int]]]:
        extend_lens_cpu = forward_batch.extend_seq_lens_cpu
        prefix_lens_cpu = getattr(forward_batch, "extend_prefix_lens_cpu", None)
        if prefix_lens_cpu is None:
            prefix_lens_cpu = forward_batch.extend_prefix_lens.tolist()
        total_rows = sum(extend_lens_cpu)
        scores, input_ids = _strip_dp_padding(
            scores=scores,
            forward_batch=forward_batch,
            rows=total_rows,
        )
        out_slots = _strip_score_padding(
            scores=forward_batch.out_cache_loc,
            rows=total_rows,
            dp_attention=forward_batch.global_num_tokens_cpu is not None,
            name="out_cache_loc",
        )
        cu_seqlens = torch.nn.functional.pad(
            torch.cumsum(forward_batch.extend_seq_lens, dim=0, dtype=torch.int32),
            (1, 0),
        )

        # Plan inline checkpoint rows to export during this extend fold.
        ckpt_rows_cpu: list[int] = []
        ckpt_lens_cpu: list[int] = []
        ckpt_batch_rows: list[int] = []
        mamba_ckpt_boundaries = getattr(
            forward_batch, "probe_mamba_ckpt_boundaries", None
        )
        mamba_track_indices = getattr(
            forward_batch, "probe_mamba_track_indices", None
        )
        if self._is_hybrid_ssm:
            if (
                self._enable_mamba_extra_buffer
                and mamba_ckpt_boundaries is not None
                and mamba_track_indices is not None
            ):
                row_offset = 0
                for b, (ext_len, pref_len, bound) in enumerate(
                    zip(
                        extend_lens_cpu,
                        prefix_lens_cpu,
                        mamba_ckpt_boundaries,
                    )
                ):
                    if bound > pref_len and bound <= pref_len + ext_len:
                        ckpt_rows_cpu.append(row_offset + (bound - pref_len) - 1)
                        ckpt_lens_cpu.append(bound)
                        ckpt_batch_rows.append(b)
                    row_offset += ext_len
        else:
            stride = self.page_size
            row_offset = 0
            for ext_len, pref_len in zip(extend_lens_cpu, prefix_lens_cpu):
                first_mult = ((pref_len // stride) + 1) * stride
                end_pos = pref_len + ext_len
                for m in range(first_mult, end_pos + 1, stride):
                    ckpt_rows_cpu.append(row_offset + (m - pref_len) - 1)
                    ckpt_lens_cpu.append(m)
                row_offset += ext_len

        checkpoint_rows: Optional[torch.Tensor] = None
        ckpt_lens: Optional[torch.Tensor] = None
        ckpt_b_idx: Optional[torch.Tensor] = None
        if ckpt_rows_cpu:
            if self._is_hybrid_ssm:
                ckpt_meta = self._h2d_int64(
                    [ckpt_rows_cpu, ckpt_lens_cpu, ckpt_batch_rows]
                )
                checkpoint_rows, ckpt_lens, ckpt_b_idx = (
                    ckpt_meta[0],
                    ckpt_meta[1],
                    ckpt_meta[2],
                )
            else:
                ckpt_meta = self._h2d_int64([ckpt_rows_cpu, ckpt_lens_cpu])
                checkpoint_rows, ckpt_lens = ckpt_meta[0], ckpt_meta[1]
        aggregated, new_state, checkpoints = self._fold_with_checkpoints(
            scores=scores,
            req_pool_indices=forward_batch.req_pool_indices,
            cu_seqlens=cu_seqlens,
            prefix_lens=forward_batch.extend_prefix_lens,
            input_ids=input_ids,
            fold_lens=None,
            checkpoint_rows=checkpoint_rows,
        )
        # Store scalar output scores per KV slot after fold.
        self.slot_scores.write(
            slots=out_slots, scores=aggregated, token_ids=input_ids
        )

        # Write exported checkpoints into ProbeCheckpointPool.
        if checkpoint_rows is not None:
            assert ckpt_lens is not None
            ckpt_tokens = input_ids.index_select(0, checkpoint_rows)
            if self._is_hybrid_ssm:
                assert mamba_track_indices is not None and ckpt_b_idx is not None
                track_slots = self._translate_mamba_slots(
                    mamba_track_indices.index_select(0, ckpt_b_idx)
                )
                self.checkpoint_pool.write(
                    slots=track_slots,
                    states=checkpoints,
                    prefix_lens=ckpt_lens,
                    last_token_ids=ckpt_tokens,
                )
            else:
                dst_slots = (
                    out_slots.index_select(0, checkpoint_rows).to(torch.int64)
                    // self.page_size
                )
                self.checkpoint_pool.write(
                    slots=dst_slots,
                    states=checkpoints,
                    prefix_lens=ckpt_lens,
                    last_token_ids=ckpt_tokens,
                )
        elif self._is_hybrid_ssm and not self._enable_mamba_extra_buffer:
            # no_buffer mode: active mamba_pool_idx itself is donated on finish.
            assert self._get_mamba_indices is not None
            dst_slots = self._get_mamba_indices(forward_batch.req_pool_indices)
            end_lens = (
                forward_batch.extend_prefix_lens.to(torch.int64)
                + forward_batch.extend_seq_lens.to(torch.int64)
            )
            last_rows = (cu_seqlens[1:].to(torch.int64) - 1).clamp(min=0)
            has_rows = forward_batch.extend_seq_lens > 0
            dst_slots = torch.where(has_rows, dst_slots, DISCARD_CKPT_SLOT)
            self.checkpoint_pool.write(
                slots=dst_slots,
                states=new_state,
                prefix_lens=end_lens,
                last_token_ids=input_ids.index_select(0, last_rows),
            )
        reduce_lens = getattr(forward_batch, "probe_prompt_reduce_lens", None)
        if reduce_lens is None:
            return aggregated, None, None
        parts: list[torch.Tensor] = []
        row_lens: list[int] = []
        reduced_counts: list[int] = []
        row_offset = 0
        for ext_len, pref_len, prompt_limit in zip(
            extend_lens_cpu, prefix_lens_cpu, reduce_lens
        ):
            slice_b = aggregated[row_offset : row_offset + ext_len]
            row_offset += ext_len
            n_prompt = (
                min(ext_len, max(0, prompt_limit - pref_len)) if prompt_limit > 0 else 0
            )
            if n_prompt > 0:
                parts.append(_masked_amax_rows(slice_b[:n_prompt]))
                if n_prompt < ext_len:
                    parts.append(slice_b[n_prompt:])
                row_lens.append(1 + (ext_len - n_prompt))
                reduced_counts.append(n_prompt)
            else:
                if ext_len > 0:
                    parts.append(slice_b)
                row_lens.append(ext_len)
                reduced_counts.append(0)
        if not parts:
            packed = aggregated[:0]
        elif len(parts) == 1:
            packed = parts[0]
        else:
            packed = torch.cat(parts, dim=0)
        return packed, row_lens, reduced_counts

    def _fold_decode(
        self, scores: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        batch = forward_batch.batch_size
        scores, input_ids = _strip_dp_padding(
            scores=scores, forward_batch=forward_batch, rows=batch
        )
        out_slots = _strip_score_padding(
            scores=forward_batch.out_cache_loc,
            rows=batch,
            dp_attention=forward_batch.global_num_tokens_cpu is not None,
            name="out_cache_loc",
        )
        req_slots = forward_batch.req_pool_indices[:batch]
        seq_lens = forward_batch.seq_lens[:batch]
        mamba_track_mask = None
        mamba_track_indices = None
        if self._is_hybrid_ssm and self._enable_mamba_extra_buffer:
            mamba_track_mask = getattr(forward_batch, "mamba_track_mask", None)
            mamba_track_indices = getattr(
                forward_batch, "probe_mamba_track_indices", None
            )
            if mamba_track_mask is not None and mamba_track_indices is not None:
                mamba_track_mask = mamba_track_mask[:batch]
                mamba_track_indices = mamba_track_indices[:batch]
            else:
                mamba_track_mask = None
                mamba_track_indices = None

        bucket_b = self._pick_graph_bucket(batch)
        has_mamba_track = mamba_track_mask is not None and mamba_track_indices is not None
        if bucket_b is not None and self._can_use_cuda_graph():
            key = (bucket_b, has_mamba_track, scores.dtype)
            entry = self._decode_graphs.get(key)
            if entry is not None or torch.cuda.get_sync_debug_mode() == 0:
                if entry is None:
                    entry = self._capture_decode_graph(bucket_b, has_mamba_track, scores.dtype)
                    self._decode_graphs[key] = entry
                return entry.replay(
                    batch,
                    scores=scores,
                    req_pool_indices=req_slots,
                    seq_lens=seq_lens,
                    input_ids=input_ids,
                    out_slots=out_slots,
                    mamba_track_mask=mamba_track_mask,
                    mamba_track_indices=mamba_track_indices,
                )

        return self._run_decode_body(
            scores=scores,
            req_pool_indices=req_slots,
            seq_lens=seq_lens,
            input_ids=input_ids,
            out_slots=out_slots,
            mamba_track_mask=mamba_track_mask,
            mamba_track_indices=mamba_track_indices,
            allow_discard_rows=False,
        )

    def _run_decode_body(
        self,
        *,
        scores: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        input_ids: torch.Tensor,
        out_slots: torch.Tensor,
        mamba_track_mask: Optional[torch.Tensor],
        mamba_track_indices: Optional[torch.Tensor],
        allow_discard_rows: bool = False,
    ) -> torch.Tensor:
        req_slots = req_pool_indices.to(torch.int64)
        seq_lens64 = seq_lens.to(torch.int64)
        aggregated, new_state = self._decode_with_state(
            scores=scores,
            req_pool_indices=req_slots,
            prefix_lens=seq_lens64 - 1,
            input_ids=input_ids,
            allow_discard_rows=allow_discard_rows,
        )
        self.slot_scores.write(
            slots=out_slots, scores=aggregated, token_ids=input_ids
        )

        # Save fold state checkpoint when crossing a boundary (zero host sync on
        # hybrid SSM and direct-page pure-attention).
        if self._is_hybrid_ssm:
            if self._enable_mamba_extra_buffer:
                if mamba_track_mask is not None and mamba_track_indices is not None:
                    track_slots = self._translate_mamba_slots(mamba_track_indices)
                    dst = torch.where(
                        mamba_track_mask,
                        track_slots,
                        DISCARD_CKPT_SLOT,
                    )
                    self.checkpoint_pool.write(
                        slots=dst,
                        states=new_state,
                        prefix_lens=seq_lens64,
                        last_token_ids=input_ids,
                    )
            else:
                assert self._get_mamba_indices is not None
                dst = self._get_mamba_indices(req_slots)
                self.checkpoint_pool.write(
                    slots=dst,
                    states=new_state,
                    prefix_lens=seq_lens64,
                    last_token_ids=input_ids,
                )
        else:
            at_boundary = (seq_lens64 % self.page_size) == 0
            if allow_discard_rows:
                at_boundary = at_boundary & (req_slots != self._discard_req_idx)
            dst = torch.where(
                at_boundary,
                out_slots.to(torch.int64) // self.page_size,
                DISCARD_CKPT_SLOT,
            )
            self.checkpoint_pool.write(
                slots=dst,
                states=new_state,
                prefix_lens=seq_lens64,
                last_token_ids=input_ids,
            )
        if self._open_spans:
            # one row per request: the open-span scores ride the graph as extra columns
            return torch.cat((aggregated, self._score_open_spans(new_state)), dim=1)
        return aggregated

    def _load_prefix_checkpoints(
        self, forward_batch: ForwardBatch
    ) -> Optional[ProbePrefixScores]:
        """Restore each prefix-hitting request's fold state in O(1) from
        ``ProbeCheckpointPool``. Gather scalar prompt scores from
        ``ProbeOutputScores`` only for requests that ask for them."""
        prefixes = forward_batch.probe_prefix_hits
        if prefixes is None or len(prefixes) != forward_batch.batch_size:
            raise RuntimeError(
                "extend batches carry one (possibly None) probe prefix hit per "
                f"request, got {None if prefixes is None else len(prefixes)} for "
                f"batch size {forward_batch.batch_size}"
            )
        hit_batch_rows: list[int] = []
        hit_lens: list[int] = []
        hit_last_tokens: list[int] = []
        gather_lens: list[int] = [0] * forward_batch.batch_size
        gather_rows: list[int] = []
        gather_ids_list: list[torch.Tensor] = []

        for row, entry in enumerate(prefixes):
            if entry is None:
                continue
            length = int(entry.length)
            if length == 0:
                continue
            last_tok = int(entry.last_token_id)
            gather_ids = entry.gather_token_ids
            hit_batch_rows.append(row)
            hit_lens.append(length)
            hit_last_tokens.append(last_tok)
            if gather_ids is not None and int(gather_ids.numel()) > 0:
                gather_lens[row] = int(gather_ids.numel())
                gather_rows.append(row)
                gather_ids_list.append(gather_ids)

        if not hit_batch_rows:
            return None

        # O(1) checkpoint state load per hitting request.
        meta = self._h2d_int64([hit_batch_rows, hit_lens, hit_last_tokens])
        b_rows, lens_t, last_toks_t = meta[0], meta[1], meta[2]
        req_slots = forward_batch.req_pool_indices.index_select(0, b_rows).to(
            torch.int64
        )
        if self._is_hybrid_ssm:
            assert self._get_mamba_indices is not None
            ckpt_slots = self._get_mamba_indices(req_slots)
        else:
            ckpt_slots = (
                self._req_to_token[req_slots, lens_t - 1].to(torch.int64)
                // self.page_size
            )
        loaded_state = self.checkpoint_pool.load(
            slots=ckpt_slots,
            expected_prefix_lens=lens_t,
            expected_last_token_ids=last_toks_t,
        )
        self._state.index_copy_(0, req_slots, loaded_state)
        self._slot_lengths.index_copy_(0, req_slots, lens_t)

        # Optional scalar score gather (no fold!) only when prompt/retracted scores
        # are requested.
        if not gather_rows:
            return None
        g_lens = [gather_lens[r] for r in gather_rows]
        total = sum(g_lens)
        if self._pin_memory and all(
            t.is_cpu and t.dtype == gather_ids_list[0].dtype for t in gather_ids_list
        ):
            pinned_ids = torch.empty(
                total, dtype=gather_ids_list[0].dtype, pin_memory=True
            )
            torch.cat(gather_ids_list, out=pinned_ids)
            token_ids = pinned_ids.to(self.device, non_blocking=True)
        else:
            token_ids = self._h2d_tensor(torch.cat(gather_ids_list))
        geom = self._h2d_int64([gather_rows, g_lens])
        g_b_rows, g_lengths = geom[0], geom[1]
        g_req_slots = forward_batch.req_pool_indices.index_select(0, g_b_rows).to(
            torch.int64
        )
        cu_seqlens = torch.nn.functional.pad(torch.cumsum(g_lengths, dim=0), (1, 0))
        owner = torch.repeat_interleave(
            torch.arange(len(gather_rows), device=self.device),
            g_lengths,
            output_size=total,
        )
        positions = torch.arange(total, device=self.device) - cu_seqlens[owner]
        kv_slots = self._req_to_token[g_req_slots[owner], positions]
        gathered = self.slot_scores.gather(
            slots=kv_slots, expected_token_ids=token_ids
        )
        reduce_lens = getattr(forward_batch, "probe_prompt_reduce_lens", None)
        if reduce_lens is None:
            return ProbePrefixScores(lens=gather_lens, aggregated=gathered)
        packed_lens = [0] * forward_batch.batch_size
        reduced_counts = [0] * forward_batch.batch_size
        parts: list[torch.Tensor] = []
        off = 0
        for row, g_len in zip(gather_rows, g_lens):
            slice_b = gathered[off : off + g_len]
            off += g_len
            prompt_limit = reduce_lens[row]
            g_prompt = min(g_len, prompt_limit) if prompt_limit > 0 else 0
            if g_prompt > 0:
                parts.append(_masked_amax_rows(slice_b[:g_prompt]))
                if g_prompt < g_len:
                    parts.append(slice_b[g_prompt:])
                packed_lens[row] = 1 + (g_len - g_prompt)
                reduced_counts[row] = g_prompt
            else:
                parts.append(slice_b)
                packed_lens[row] = g_len
        packed = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        return ProbePrefixScores(
            lens=packed_lens,
            aggregated=packed,
            reduced_prompt_counts=reduced_counts,
        )

    def _pick_graph_bucket(self, active_b: int) -> Optional[int]:
        if active_b <= 0:
            return None
        return next((b for b in self._graph_buckets if active_b <= b), None)

    def _can_use_cuda_graph(self) -> bool:
        return (
            self._use_cuda_graph
            and self.device.type == "cuda"
            and not torch.cuda.is_current_stream_capturing()
            and not (self._is_hybrid_ssm and not self._enable_mamba_extra_buffer)
        )

    def _capture_graph(
        self,
        *,
        bucket_b: int,
        stride: int,
        inputs: dict[str, tuple[torch.Tensor, Optional[int | bool]]],
        body: Callable[[], torch.Tensor],
        constants: tuple[torch.Tensor, ...] = (),
    ) -> _FoldGraph:
        """Warm up ``body`` on discard buffers, then capture it into a CUDA graph."""
        if self._graph_pool is None:
            self._graph_pool = torch.cuda.graph_pool_handle()
        if self._graph_stream is None:
            self._graph_stream = torch.cuda.Stream(device=self.device)
        current_stream = torch.cuda.current_stream(self.device)
        self._graph_stream.wait_stream(current_stream)
        with torch.cuda.stream(self._graph_stream):
            static_out = torch.empty_like(body())
        current_stream.wait_stream(self._graph_stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            graph,
            pool=self._graph_pool,
            stream=self._graph_stream,
            capture_error_mode="thread_local",
        ):
            static_out.copy_(body())
        return _FoldGraph(
            graph=graph,
            bucket_b=bucket_b,
            stride=stride,
            inputs=inputs,
            constants=constants,
            output=static_out,
        )

    def _capture_decode_graph(
        self, bucket_b: int, has_mamba_track: bool, scores_dtype: torch.dtype
    ) -> _FoldGraph:
        dev = self.device
        inputs: dict[str, tuple[torch.Tensor, Optional[int | bool]]] = {
            "scores": (torch.zeros((bucket_b, self.score_width), dtype=scores_dtype, device=dev), None),
            "req_pool_indices": (torch.full((bucket_b,), self._discard_req_idx, dtype=torch.int64, device=dev), self._discard_req_idx),
            "seq_lens": (torch.ones((bucket_b,), dtype=torch.int64, device=dev), 1),
            "input_ids": (torch.zeros((bucket_b,), dtype=torch.int64, device=dev), None),
            "out_slots": (torch.full((bucket_b,), DISCARD_SLOT, dtype=torch.int64, device=dev), DISCARD_SLOT),
        }
        if has_mamba_track:
            inputs["mamba_track_mask"] = (torch.zeros((bucket_b,), dtype=torch.bool, device=dev), False)
            inputs["mamba_track_indices"] = (torch.full((bucket_b,), DISCARD_CKPT_SLOT, dtype=torch.int64, device=dev), DISCARD_CKPT_SLOT)

        bufs = {k: v[0] for k, v in inputs.items()}
        return self._capture_graph(
            bucket_b=bucket_b,
            stride=1,
            inputs=inputs,
            body=lambda: self._run_decode_body(
                scores=bufs["scores"],
                req_pool_indices=bufs["req_pool_indices"],
                seq_lens=bufs["seq_lens"],
                input_ids=bufs["input_ids"],
                out_slots=bufs["out_slots"],
                mamba_track_mask=bufs.get("mamba_track_mask"),
                mamba_track_indices=bufs.get("mamba_track_indices"),
                allow_discard_rows=True,
            ),
        )

    def _capture_verify_graph(
        self, bucket_b: int, stride: int, has_mamba_track: bool, scores_dtype: torch.dtype
    ) -> _FoldGraph:
        dev = self.device
        inputs: dict[str, tuple[torch.Tensor, Optional[int | bool]]] = {
            "scores": (torch.zeros((bucket_b * stride, self.score_width), dtype=scores_dtype, device=dev), None),
            "req_pool_indices": (torch.full((bucket_b,), self._discard_req_idx, dtype=torch.int64, device=dev), self._discard_req_idx),
            "prefix_lens": (torch.zeros((bucket_b,), dtype=torch.int64, device=dev), 0),
            "verify_tokens": (torch.zeros((bucket_b, stride), dtype=torch.int64, device=dev), None),
            "verify_slots": (torch.full((bucket_b, stride), DISCARD_SLOT, dtype=torch.int64, device=dev), DISCARD_SLOT),
            "commit_lens": (torch.zeros((bucket_b,), dtype=torch.int64, device=dev), 0),
        }
        if has_mamba_track:
            inputs["mamba_track_indices"] = (torch.full((bucket_b,), DISCARD_CKPT_SLOT, dtype=torch.int64, device=dev), DISCARD_CKPT_SLOT)
            inputs["mamba_steps_to_track"] = (torch.full((bucket_b,), -1, dtype=torch.int64, device=dev), -1)
        if self._open_spans:
            inputs["open_lens"] = (torch.zeros((bucket_b,), dtype=torch.int64, device=dev), 0)

        cu_seqlens = torch.arange(0, (bucket_b + 1) * stride, stride, dtype=torch.int32, device=dev)
        row_base = torch.arange(bucket_b, dtype=torch.int64, device=dev) * stride
        bufs = {k: v[0] for k, v in inputs.items()}
        return self._capture_graph(
            bucket_b=bucket_b,
            stride=stride,
            inputs=inputs,
            constants=(cu_seqlens, row_base),
            body=lambda: self._run_verify_body(
                scores=bufs["scores"],
                req_pool_indices=bufs["req_pool_indices"],
                prefix_lens=bufs["prefix_lens"],
                verify_tokens=bufs["verify_tokens"],
                verify_slots=bufs["verify_slots"],
                commit_lens=bufs["commit_lens"],
                mamba_track_indices=bufs.get("mamba_track_indices"),
                mamba_steps_to_track=bufs.get("mamba_steps_to_track"),
                cu_seqlens=cu_seqlens,
                row_base=row_base,
                open_lens=bufs.get("open_lens"),
                allow_discard_rows=True,
            ),
        )

    def process_chain_verify(
        self,
        logits_output: LogitsProcessorOutput,
        *,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        verify_tokens: torch.Tensor,
        verify_slots: torch.Tensor,
        commit_lens: torch.Tensor,
        dp_attention: bool,
        mamba_track_indices: Optional[torch.Tensor] = None,
        mamba_steps_to_track: Optional[torch.Tensor] = None,
        fold_caps: Optional[Sequence[int]] = None,
    ) -> None:
        """Fold the first ``commit_lens[b]`` rows of each ``[B, stride]`` verify block,
        exporting any crossed checkpoint inline via ``checkpoint_rows`` + ``fold_lengths``.

        The open span is read after ``min(commit_lens[b], fold_caps[b] - prefix_lens[b])``
        rows: a run accepted past the length budget leaves tokens the request drops,
        and the end of the request reads the span before them."""
        batch, stride = (int(size) for size in verify_tokens.shape)
        open_lens = self._verify_open_lens(batch, prefix_lens, commit_lens, fold_caps)
        scores = _strip_score_padding(
            scores=logits_output.probe_scores,
            rows=batch * stride,
            dp_attention=dp_attention,
            name="probe scores",
        )
        bucket_b = self._pick_graph_bucket(batch)
        has_mamba_track = (
            self._is_hybrid_ssm
            and self._enable_mamba_extra_buffer
            and mamba_track_indices is not None
            and mamba_steps_to_track is not None
        )
        if bucket_b is not None and stride > 0 and self._can_use_cuda_graph():
            key = (bucket_b, stride, has_mamba_track, scores.dtype)
            entry = self._verify_graphs.get(key)
            if entry is not None or torch.cuda.get_sync_debug_mode() == 0:
                if entry is None:
                    entry = self._capture_verify_graph(
                        bucket_b, stride, has_mamba_track, scores.dtype
                    )
                    self._verify_graphs[key] = entry
                logits_output.probe_aggregated = entry.replay(
                    batch,
                    scores=scores,
                    req_pool_indices=req_pool_indices,
                    prefix_lens=prefix_lens,
                    verify_tokens=verify_tokens,
                    verify_slots=verify_slots,
                    commit_lens=commit_lens,
                    mamba_track_indices=mamba_track_indices,
                    mamba_steps_to_track=mamba_steps_to_track,
                    open_lens=open_lens,
                )
                self._split_verify_output(logits_output, batch, stride)
                return

        logits_output.probe_aggregated = self._run_verify_body(
            scores=scores,
            req_pool_indices=req_pool_indices,
            prefix_lens=prefix_lens,
            verify_tokens=verify_tokens,
            verify_slots=verify_slots,
            commit_lens=commit_lens,
            mamba_track_indices=mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            open_lens=open_lens,
            allow_discard_rows=False,
        )
        self._split_verify_output(logits_output, batch, stride)

    def _verify_open_lens(
        self,
        batch: int,
        prefix_lens: torch.Tensor,
        commit_lens: torch.Tensor,
        fold_caps: Optional[Sequence[int]],
    ) -> Optional[torch.Tensor]:
        """``[B]`` committed rows after which each request's open span is read."""
        if not self._open_spans:
            return None
        commit = commit_lens[:batch].to(torch.int64)
        if fold_caps is None:
            return commit
        caps = list(fold_caps)[:batch]
        caps += [_NO_FOLD_CAP] * (batch - len(caps))
        caps_dev = (
            torch.tensor(caps, dtype=torch.int64)
            .pin_memory()
            .to(self.device, non_blocking=True)
        )
        budget = (caps_dev - prefix_lens[:batch].to(torch.int64)).clamp(min=1)
        return torch.minimum(budget, commit)

    def _split_verify_output(
        self, logits_output: LogitsProcessorOutput, batch: int, stride: int
    ) -> None:
        """With open spans the verify body returns ``[rows, 2P]``: the folded rows,
        then each request's open-span row repeated over its block."""
        if not self._open_spans:
            logits_output.probe_open_rows = None
            return
        width = self._probe_set.output_width
        out = logits_output.probe_aggregated
        logits_output.probe_aggregated = out[:, :width].contiguous()
        logits_output.probe_open_rows = out[0 : batch * stride : stride, width:].contiguous()

    def _run_verify_body(
        self,
        *,
        scores: torch.Tensor,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        verify_tokens: torch.Tensor,
        verify_slots: torch.Tensor,
        commit_lens: torch.Tensor,
        mamba_track_indices: Optional[torch.Tensor],
        mamba_steps_to_track: Optional[torch.Tensor],
        cu_seqlens: Optional[torch.Tensor] = None,
        row_base: Optional[torch.Tensor] = None,
        open_lens: Optional[torch.Tensor] = None,
        allow_discard_rows: bool = False,
    ) -> torch.Tensor:
        batch, stride = (int(size) for size in verify_tokens.shape)
        if cu_seqlens is None:
            cu_seqlens = torch.arange(
                0,
                (batch + 1) * stride,
                stride,
                dtype=torch.int32,
                device=self.device,
            )
        flat_tokens = verify_tokens.reshape(-1)
        committed_slots = _committed_verify_slots(
            verify_slots=verify_slots, commit_lens=commit_lens
        )
        prefix64 = prefix_lens.to(torch.int64)
        commit64 = commit_lens.to(torch.int64)
        if row_base is None:
            row_base = (
                torch.arange(batch, dtype=torch.int64, device=self.device) * stride
            )

        # Determine inline checkpoint rows (zero host sync on hybrid & direct-page).
        checkpoint_rows: Optional[torch.Tensor] = None
        hybrid_track_valid: Optional[torch.Tensor] = None
        hybrid_track_step: Optional[torch.Tensor] = None
        pure_multi = False
        pure_crossed: Optional[torch.Tensor] = None
        pure_step: Optional[torch.Tensor] = None

        if self._is_hybrid_ssm:
            if (
                self._enable_mamba_extra_buffer
                and mamba_track_indices is not None
                and mamba_steps_to_track is not None
            ):
                hybrid_track_valid = mamba_steps_to_track >= 0
                hybrid_track_step = mamba_steps_to_track.clamp(min=0).to(torch.int64)
                # -1 skips non-crossing requests in goodfire-inference with zero host sync.
                checkpoint_rows = torch.where(
                    hybrid_track_valid, row_base + hybrid_track_step, -1
                )
        else:
            s = self.page_size
            if s < stride:
                # Multiple boundaries may fall inside one verify block (e.g. page_size=1).
                pure_multi = True
                offsets = torch.arange(stride, device=self.device)
                abs_lens = (prefix64[:, None] + offsets[None, :] + 1).reshape(-1)
                valid_b = ((abs_lens % s) == 0) & (
                    (offsets[None, :] < commit64[:, None]).reshape(-1)
                )
                checkpoint_rows = torch.where(
                    valid_b,
                    torch.arange(batch * stride, dtype=torch.int64, device=self.device),
                    -1,
                )
            else:
                post = prefix64 + commit64
                pure_crossed = (prefix64 // s) != (post // s)
                boundary = (post // s) * s
                pure_step = (boundary - prefix64 - 1).clamp(min=0)
                checkpoint_rows = torch.where(
                    pure_crossed, row_base + pure_step, -1
                )

        # the open-span state rides the same fold as extra checkpoint rows
        fold_ckpt_rows = checkpoint_rows
        num_ckpts = 0 if checkpoint_rows is None else int(checkpoint_rows.numel())
        if open_lens is not None:
            open_lens64 = open_lens.to(torch.int64)
            open_rows = torch.where(open_lens64 > 0, row_base + open_lens64 - 1, -1)
            fold_ckpt_rows = (
                open_rows
                if checkpoint_rows is None
                else torch.cat((checkpoint_rows, open_rows))
            )
        aggregated, new_state, checkpoints = self._fold_with_checkpoints(
            scores=scores,
            req_pool_indices=req_pool_indices,
            cu_seqlens=cu_seqlens,
            prefix_lens=prefix_lens,
            input_ids=flat_tokens,
            fold_lens=commit_lens,
            checkpoint_rows=fold_ckpt_rows,
            allow_discard_rows=allow_discard_rows,
        )
        open_states = None
        if open_lens is not None:
            open_states = checkpoints[num_ckpts:]
            checkpoints = checkpoints[:num_ckpts]
        self.slot_scores.write(
            slots=committed_slots,
            scores=aggregated,
            token_ids=flat_tokens,
        )

        if self._is_hybrid_ssm:
            if (
                hybrid_track_valid is not None
                and hybrid_track_step is not None
                and mamba_track_indices is not None
                and checkpoint_rows is not None
            ):
                track_slots = self._translate_mamba_slots(mamba_track_indices[:batch])
                dst = torch.where(
                    hybrid_track_valid, track_slots, DISCARD_CKPT_SLOT
                )
                ckpt_lens = prefix64 + hybrid_track_step + 1
                ckpt_tokens = flat_tokens.index_select(0, checkpoint_rows.clamp(min=0))
                self.checkpoint_pool.write(
                    slots=dst,
                    states=checkpoints,
                    prefix_lens=ckpt_lens,
                    last_token_ids=ckpt_tokens,
                )
            elif not self._enable_mamba_extra_buffer:
                assert self._get_mamba_indices is not None
                dst = self._get_mamba_indices(req_pool_indices)
                last_rows = row_base + commit64 - 1
                self.checkpoint_pool.write(
                    slots=dst,
                    states=new_state,
                    prefix_lens=prefix64 + commit64,
                    last_token_ids=flat_tokens.index_select(0, last_rows),
                )
        else:
            s = self.page_size
            if pure_multi:
                offsets = torch.arange(stride, device=self.device)
                abs_lens = (prefix64[:, None] + offsets[None, :] + 1).reshape(-1)
                at_b = (abs_lens % s) == 0
                committed_mask = (offsets[None, :] < commit64[:, None]).reshape(-1)
                valid_b = at_b & committed_mask
                dst = torch.where(
                    valid_b,
                    committed_slots // self.page_size,
                    DISCARD_CKPT_SLOT,
                )
                self.checkpoint_pool.write(
                    slots=dst,
                    states=checkpoints,
                    prefix_lens=abs_lens,
                    last_token_ids=flat_tokens,
                )
            else:
                assert (
                    pure_crossed is not None
                    and pure_step is not None
                    and checkpoint_rows is not None
                )
                safe_rows = checkpoint_rows.clamp(min=0)
                ckpt_lens = prefix64 + pure_step + 1
                ckpt_tokens = flat_tokens.index_select(0, safe_rows)
                kv_at = committed_slots.index_select(0, safe_rows)
                dst = torch.where(
                    pure_crossed,
                    kv_at // self.page_size,
                    DISCARD_CKPT_SLOT,
                )
                self.checkpoint_pool.write(
                    slots=dst,
                    states=checkpoints,
                    prefix_lens=ckpt_lens,
                    last_token_ids=ckpt_tokens,
                )

        if open_states is not None:
            # one open row per request, repeated over its block to share the rows
            opened = self._score_open_spans(open_states).repeat_interleave(stride, dim=0)
            return torch.cat((aggregated, opened), dim=1)
        return aggregated

    def _fold_with_checkpoints(
        self,
        *,
        scores: torch.Tensor,
        req_pool_indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
        prefix_lens: torch.Tensor,
        input_ids: torch.Tensor,
        fold_lens: Optional[torch.Tensor],
        checkpoint_rows: Optional[torch.Tensor] = None,
        allow_discard_rows: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fold request ``b``'s packed rows; returns ``(aggregated, state, checkpoints)``."""
        import goodfire_inference

        rows = int(scores.shape[0])
        slots = req_pool_indices.to(torch.int64)
        prefix = prefix_lens.to(torch.int64)
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.int64)
        max_slot = self._discard_req_idx if allow_discard_rows else self.pool_size - 1
        torch._assert_async(
            (cu_seqlens[0] == 0)
            & (cu_seqlens[-1] == rows)
            & (lengths >= 0).all()
            & ((slots >= 0) & (slots <= max_slot)).all()
            & (prefix >= 0).all(),
            "probe fold geometry does not match its rows or slots",
        )
        folded = lengths
        if fold_lens is not None:
            folded = fold_lens.to(torch.int64)
            if allow_discard_rows:
                is_discard = slots == self._discard_req_idx
                folded_ok = torch.where(
                    is_discard,
                    folded == 0,
                    (folded > 0) & (folded <= lengths),
                )
            else:
                folded_ok = (folded > 0) & (folded <= lengths)
            torch._assert_async(
                folded_ok.all(),
                "probe fold_lens must fold between 1 and all of each request's rows",
            )
        self._assert_slots_at_prefix(slots, prefix)
        incoming = torch.where(
            (prefix == 0)[:, None],
            self._initial_state,
            self._state.index_select(0, slots),
        )
        aggregated, state, checkpoints = goodfire_inference.probe_fold_continual_prefill(
            self._probe_set,
            scores.contiguous(),
            input_ids,
            cu_seqlens,
            incoming,
            checkpoint_rows=checkpoint_rows,
            fold_lengths=folded if fold_lens is not None else None,
        )
        self._state.index_copy_(0, slots, state)
        self._slot_lengths.index_copy_(0, slots, prefix + folded)
        return aggregated, state, checkpoints

    def _decode_with_state(
        self,
        *,
        scores: torch.Tensor,
        req_pool_indices: torch.Tensor,
        prefix_lens: torch.Tensor,
        input_ids: torch.Tensor,
        allow_discard_rows: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fold one row per request continuing a sequence; returns ``(aggregated, state)``."""
        import goodfire_inference

        slots = req_pool_indices.to(torch.int64)
        prefix = prefix_lens.to(torch.int64)
        is_discard = (slots == self._discard_req_idx) if allow_discard_rows else None
        max_slot = self._discard_req_idx if allow_discard_rows else self.pool_size - 1
        prefix_ok = (
            torch.where(is_discard, prefix == 0, prefix > 0)
            if is_discard is not None
            else (prefix > 0)
        )
        torch._assert_async(
            ((slots >= 0) & (slots <= max_slot)).all() & prefix_ok.all(),
            "probe decode continues a sequence in a live slot",
        )
        self._assert_slots_at_prefix(slots, prefix)
        incoming = self._state.index_select(0, slots)
        if is_discard is not None:
            incoming = torch.where(is_discard[:, None], self._initial_state, incoming)
        aggregated, state = goodfire_inference.probe_fold_decode(
            self._probe_set,
            scores.contiguous(),
            input_ids,
            incoming,
        )
        self._state.index_copy_(0, slots, state)
        next_len = (
            torch.where(is_discard, 0, prefix + 1)
            if is_discard is not None
            else (prefix + 1)
        )
        self._slot_lengths.index_copy_(0, slots, next_len)
        return aggregated, state

    def _h2d_int64(self, values) -> torch.Tensor:
        """Stage a host int64 list/nested-list in pinned memory (CachingHostAllocator)
        and enqueue a non-blocking H2D DMA on the current CUDA stream."""
        pin = self._pin_memory
        return torch.tensor(values, dtype=torch.int64, pin_memory=pin).to(
            self.device, non_blocking=pin
        )

    def _h2d_tensor(
        self, tensor: torch.Tensor, *, dtype: Optional[torch.dtype] = None
    ) -> torch.Tensor:
        """Move ``tensor`` to ``self.device`` via pinned staging when on CPU."""
        if tensor.device == self.device:
            return tensor if dtype is None else tensor.to(dtype=dtype)
        if tensor.is_cpu and self._pin_memory:
            if dtype is not None and tensor.dtype != dtype:
                pin = torch.empty(tensor.shape, dtype=dtype, pin_memory=True)
                pin.copy_(tensor)
                return pin.to(self.device, non_blocking=True)
            if not tensor.is_pinned():
                tensor = tensor.pin_memory()
            return tensor.to(self.device, non_blocking=True)
        return tensor.to(device=self.device, dtype=dtype)

    def _assert_slots_at_prefix(
        self, slots: torch.Tensor, prefix: torch.Tensor
    ) -> None:
        at = self._slot_lengths.index_select(0, slots)
        torch._assert_async(
            ((prefix == 0) | (at == prefix)).all(),
            "probe slot state is not at the extend prefix: a request continued "
            "without its fold state (missing checkpoint load or out-of-order fold)",
        )

    def snapshot_slot_cpu(self, req_pool_idx: int) -> tuple[torch.Tensor, int]:
        """Copy one active request slot's FP32 fold state and position to CPU."""
        idx = int(req_pool_idx)
        if not (0 <= idx < self.pool_size):
            raise ValueError(f"invalid probe req_pool_idx={idx} (pool_size={self.pool_size})")
        slot_len = int(self._slot_lengths[idx].item())
        state_cpu = self._state[idx].detach().to(device="cpu", dtype=torch.float32).contiguous()
        return state_cpu, slot_len

    def restore_slot(
        self, req_pool_idx: int, state: torch.Tensor, prefix_len: int
    ) -> None:
        """Restore one active request slot's fold state and position (PD handoff
        or retraction restore)."""
        idx = int(req_pool_idx)
        if not (0 <= idx < self.pool_size):
            raise ValueError(f"invalid probe req_pool_idx={idx} (pool_size={self.pool_size})")
        if prefix_len < 0:
            raise ValueError(f"invalid probe prefix_len={prefix_len}")
        if state.ndim != 1 or int(state.shape[0]) != int(self._state.shape[1]):
            raise ValueError(
                f"probe state shape {tuple(state.shape)} does not match "
                f"expected ({self._state.shape[1]},)"
            )
        self._state[idx].copy_(
            self._h2d_tensor(state, dtype=self._state.dtype),
            non_blocking=self._pin_memory,
        )
        self._slot_lengths[idx] = int(prefix_len)

    def reset_slot_to_initial(self, req_pool_idx: int, prefix_len: int) -> None:
        """Seed a slot with initial fold state at ``prefix_len`` (fake PD transfer /
        decode health checks that have no prefill peer)."""
        self.restore_slot(req_pool_idx, self._initial_state[0], prefix_len)
