# SPDX-License-Identifier: Apache-2.0
"""Host side of the GPU probe fold: files folded per-token ``[N, P]`` float32
arrays (and GPU-reduced ``[1, P]`` prompt maxima) into each request's chunk lists."""

from __future__ import annotations

from itertools import accumulate
from typing import TYPE_CHECKING, Optional, Sequence

import msgspec
import numpy as np
import torch

from sglang.srt.managers.req_types import FINISH_MATCHED_STR, FINISHED_MATCHED_REGEX

if TYPE_CHECKING:
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.schedule_batch import Req


class ProbeHostPrefixScores(msgspec.Struct, frozen=True, kw_only=True):
    """Scalar prompt scores gathered for reused prefixes, on the host."""

    # per request of the batch: rows in ``aggregated``.
    lens: list[int]
    # per request: its first gathered row in ``aggregated``.
    row_offsets: list[int]
    # [sum(lens), P] request-major contiguous float32.
    aggregated: np.ndarray
    # When any request reduced prompt rows on-device: logical prompt tokens
    # collapsed into row 0 of each request's slice (0 = unreduced).
    reduced_prompt_counts: Optional[list[int]] = None


class ProbeHostStep(msgspec.Struct, frozen=True, kw_only=True):
    """One batch's fold output, on the host."""

    # [T, P] packed contiguous float32.
    aggregated: np.ndarray
    # None when no request in the batch gathered reused-prefix scores.
    prefix_scores: Optional[ProbeHostPrefixScores]
    # Per-request packed row counts and reduced prompt token counts when any
    # extend request reduced prompt rows on-device.
    extend_row_lens: Optional[list[int]] = None
    extend_reduced_prompt_counts: Optional[list[int]] = None
    # [B, P] score of the span each request has open after the batch; None when
    # no probe can leave one open.
    open_rows: Optional[np.ndarray] = None


def _to_host_f32(tensor: torch.Tensor) -> np.ndarray:
    """Zero-copy view as contiguous CPU float32 ndarray when already on host."""
    return np.ascontiguousarray(
        tensor.detach().to(device="cpu", dtype=torch.float32).numpy()
    )


def _masked_amax_np(rows: np.ndarray) -> np.ndarray:
    """Reduce ``[N, P]`` float32 rows to ``[1, P]`` finite masked max (NaN if none)."""
    finite = np.isfinite(rows)
    mx = np.where(finite, rows, np.float32(-np.inf)).max(axis=0, keepdims=True)
    return np.ascontiguousarray(
        np.where(finite.any(axis=0, keepdims=True), mx, np.float32(np.nan)),
        dtype=np.float32,
    )


def _merge_masked_max_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Merge two ``[1, P]`` finite masked maxima."""
    a_fin = np.isfinite(a)
    b_fin = np.isfinite(b)
    mx = np.maximum(
        np.where(a_fin, a, np.float32(-np.inf)),
        np.where(b_fin, b, np.float32(-np.inf)),
    )
    return np.ascontiguousarray(
        np.where(a_fin | b_fin, mx, np.float32(np.nan)),
        dtype=np.float32,
    )


def probe_host_step(*, logits_output: LogitsProcessorOutput) -> ProbeHostStep:
    """Host view of a batch's fold output; overlap results were already copied
    by GenerationBatchResult.copy_to_cpu."""
    prefix_scores = logits_output.probe_prefix_scores
    return ProbeHostStep(
        aggregated=_to_host_f32(logits_output.probe_aggregated),
        prefix_scores=(
            None
            if prefix_scores is None
            else ProbeHostPrefixScores(
                lens=prefix_scores.lens,
                row_offsets=list(accumulate(prefix_scores.lens, initial=0))[:-1],
                aggregated=_to_host_f32(prefix_scores.aggregated),
                reduced_prompt_counts=prefix_scores.reduced_prompt_counts,
            )
        ),
        extend_row_lens=logits_output.probe_extend_row_lens,
        extend_reduced_prompt_counts=logits_output.probe_extend_reduced_prompt_counts,
        open_rows=(
            None
            if getattr(logits_output, "probe_open_rows", None) is None
            else _to_host_f32(logits_output.probe_open_rows)
        ),
    )


def _hold_open_row(req: Req, step: ProbeHostStep, index: int, pos: int) -> None:
    """Keep the open-span score after position ``pos - 1``: the row of position
    ``pos`` if the request ends there (no forward folds a request's last token)."""
    if step.open_rows is not None:
        req.probe_open_row = (pos, step.open_rows[index : index + 1].copy())


def consume_prefill_probe_rows(
    *,
    req: Req,
    index: int,
    step: ProbeHostStep,
    row_offset: int,
    nrows: int,
    pos: int,
) -> None:
    """File request ``index``'s packed rows ``[row_offset, + nrows)``, which
    describe absolute positions starting at ``pos``."""
    if not req.return_probe_scores:
        return
    prefix_scores = step.prefix_scores
    if prefix_scores is not None and prefix_scores.lens[index]:
        start = prefix_scores.row_offsets[index]
        p_reduced = (
            0
            if prefix_scores.reduced_prompt_counts is None
            else prefix_scores.reduced_prompt_counts[index]
        )
        _file_prefill_rows(
            req=req,
            rows=prefix_scores.aggregated[start : start + prefix_scores.lens[index]],
            pos=0,
            reduced_prompt_count=p_reduced,
        )
    e_reduced = (
        0
        if step.extend_reduced_prompt_counts is None
        else step.extend_reduced_prompt_counts[index]
    )
    _file_prefill_rows(
        req=req,
        rows=step.aggregated[row_offset : row_offset + nrows],
        pos=pos,
        reduced_prompt_count=e_reduced,
    )
    # a reduced chunk's row 0 stands for e_reduced prompt positions
    logical = nrows if not e_reduced else e_reduced + nrows - 1
    _hold_open_row(req, step, index, pos + logical)


def consume_decode_probe_rows(
    *, req: Req, index: int, step: ProbeHostStep, accept_len: int, stride: int
) -> None:
    """File the first ``accept_len`` rows of request ``index``'s strided block;
    row ``j`` scores the output token fed in at that slot."""
    if not req.return_probe_scores or accept_len <= 0:
        return
    start = index * stride
    req.probe_scores.append(step.aggregated[start : start + accept_len].copy())
    req.probe_scores_len += accept_len
    # a verify run accepted past the length budget folds rows of tokens the request
    # drops; the fold read the open span at the budget (probe_fold_caps)
    held = req.probe_scores_len
    max_new = req.sampling_params.max_new_tokens
    if max_new is not None:
        held = min(held, max(max_new - 1, 0))
    _hold_open_row(req, step, index, len(req.origin_input_ids) + held)


def take_open_row(req: Req, num_output_tokens: int) -> Optional[np.ndarray]:
    """The row of a finished request's last token: the score of the span it left
    open, when the held open span was read before that token and one is open."""
    held = getattr(req, "probe_open_row", None)
    req.probe_open_row = None
    if held is None or num_output_tokens <= 0:
        return None
    pos, row = held
    last = len(req.origin_input_ids) + num_output_tokens - 1
    if pos > last and isinstance(
        req.finished_reason, (FINISH_MATCHED_STR, FINISHED_MATCHED_REGEX)
    ):
        # a stop string inside an accepted run: the fold read the open span past the
        # cut, so score it through the trimmed tokens, or the span they closed
        trimmed = slice_probe_chunks(
            req.probe_scores, num_output_tokens - 1, req.probe_scores_len, row.shape[1]
        )
        row = last_finite_rows(np.concatenate((trimmed, row)))
    elif pos != last:
        return None
    if not bool(np.isfinite(row).any()):
        return None
    return row


def last_finite_rows(rows: np.ndarray) -> np.ndarray:
    """``[1, P]``: per column, the last finite value of ``rows [N, P]``, else NaN."""
    finite = np.isfinite(rows)
    at = rows.shape[0] - 1 - np.argmax(finite[::-1], axis=0)
    out = rows[at, np.arange(rows.shape[1])]
    return np.where(finite.any(axis=0), out, np.nan).astype(np.float32)[None]

def _merge_prompt_max(req: Req, reduced: np.ndarray) -> None:
    if not req.prompt_probe_scores:
        req.prompt_probe_scores.append(reduced.copy())
    else:
        req.prompt_probe_scores[0] = _merge_masked_max_np(
            req.prompt_probe_scores[0], reduced
        )


def _file_prefill_rows(
    *, req: Req, rows: np.ndarray, pos: int, reduced_prompt_count: int = 0
) -> None:
    """File extend rows ``[N, P]`` starting at ``pos``; rows past the prompt
    re-prefill a retracted request's output and dedupe against the rows held."""
    nrows = int(rows.shape[0])
    prompt_len = len(req.origin_input_ids)
    if reduced_prompt_count > 0:
        if req.return_prompt_probe_scores:
            held = req.prompt_probe_scores_len
            if pos != held:
                raise ValueError(
                    f"req {req.rid}: prompt probe rows are not contiguous: next row "
                    f"is position {pos}, held rows cover [0, {held})"
                )
            _merge_prompt_max(req, rows[0:1])
            req.prompt_probe_scores_len = held + reduced_prompt_count
        out_rows = rows[1:]
        out_pos = pos + reduced_prompt_count
    else:
        n_prompt = min(nrows, max(0, prompt_len - pos))
        if n_prompt > 0 and req.return_prompt_probe_scores:
            held = req.prompt_probe_scores_len
            if pos != held:
                raise ValueError(
                    f"req {req.rid}: prompt probe rows are not contiguous: next row "
                    f"is position {pos}, held rows cover [0, {held})"
                )
            if getattr(req, "reduce_prompt_probe_scores", False):
                _merge_prompt_max(req, _masked_amax_np(rows[:n_prompt]))
            else:
                req.prompt_probe_scores.append(rows[:n_prompt].copy())
            req.prompt_probe_scores_len = held + n_prompt
        out_rows = rows[n_prompt:]
        out_pos = max(pos, prompt_len)

    if out_rows.shape[0] > 0:
        first_output = out_pos - prompt_len
        held = req.probe_scores_len
        if first_output > held:
            raise ValueError(
                f"req {req.rid}: re-prefill output probe rows start at output "
                f"index {first_output} but only {held} decode rows are held"
            )
        skip = held - first_output
        if skip < out_rows.shape[0]:
            new_out = out_rows[skip:].copy()
            req.probe_scores.append(new_out)
            req.probe_scores_len += int(new_out.shape[0])


def concat_probe_chunks(chunks: Sequence[np.ndarray], n_cols: int) -> np.ndarray:
    """Coalesce ``[k, P]`` chunks into one contiguous float32 array."""
    if not chunks:
        return np.empty((0, n_cols), dtype=np.float32)
    if len(chunks) == 1:
        return chunks[0]
    return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)


def slice_probe_chunks(
    chunks: Sequence[np.ndarray], start: int, end: int, n_cols: int
) -> np.ndarray:
    """Slice logical rows ``[start, end)`` from ``[k, P]`` chunks."""
    if end <= start:
        return np.empty((0, n_cols), dtype=np.float32)
    parts: list[np.ndarray] = []
    pos = 0
    for chunk in chunks:
        size = int(chunk.shape[0])
        c_end = pos + size
        if c_end > start and pos < end:
            lo = max(0, start - pos)
            hi = min(size, end - pos)
            parts.append(chunk if (lo == 0 and hi == size) else chunk[lo:hi])
        pos = c_end
        if pos >= end:
            break
    return concat_probe_chunks(parts, n_cols)


def take_probe_chunks_cursor(
    chunks: Sequence[np.ndarray],
    count: int,
    chunk_idx: int,
    chunk_off: int,
    n_cols: int,
) -> tuple[np.ndarray, int, int]:
    """Take ``count`` rows from ``chunks`` in O(delta) starting at ``(chunk_idx, chunk_off)``."""
    if count <= 0:
        return np.empty((0, n_cols), dtype=np.float32), chunk_idx, chunk_off
    parts: list[np.ndarray] = []
    remaining = count
    while remaining > 0:
        chunk = chunks[chunk_idx]
        avail = int(chunk.shape[0]) - chunk_off
        take = min(avail, remaining)
        parts.append(
            chunk
            if (chunk_off == 0 and take == int(chunk.shape[0]))
            else chunk[chunk_off : chunk_off + take]
        )
        remaining -= take
        if chunk_off + take == int(chunk.shape[0]):
            chunk_idx += 1
            chunk_off = 0
        else:
            chunk_off += take
    return concat_probe_chunks(parts, n_cols), chunk_idx, chunk_off
