# SPDX-License-Identifier: Apache-2.0
"""Per-KV-slot scalar folded probe output scores and token IDs.

Each KV slot stores `output_width` FP32 scalar probe scores (one per probe output,
NaN on non-emitting span tokens) plus the slot's int32 token ID. On a prefix hit,
prompt monitors gather these scalar scores directly without replaying the fold.
"""

from __future__ import annotations

import torch

# KV slot 0 is the pools' padding slot: the allocators never hand it out, so no
# cached prefix reads it. Writes that must go nowhere target it.
DISCARD_SLOT = 0

# Rows are padded to 8 bytes, so a row copies as whole 8-byte words.
_ROW_ALIGN_BYTES = 8


def _packed_row_words(n_outputs: int) -> int:
    """int32 words per packed row: P fp32 scores, one token id, padding."""
    words_per_align = _ROW_ALIGN_BYTES // 4
    return -(-(n_outputs + 1) // words_per_align) * words_per_align


class ProbeOutputScores:
    """Per-KV-slot folded output scores (`[num_slots, aligned(P + 1)]`) with a
    token-ID guard that fails closed if KV was filled without the probe forward."""

    def __init__(
        self,
        *,
        kv_token_capacity: int,
        page_size: int,
        n_outputs: int,
        device: torch.device | str,
    ) -> None:
        # the KV pools allocate capacity + page_size slots: the allocators hand
        # out [1, capacity], paged ones in whole pages past the padding page.
        self.num_slots = int(kv_token_capacity) + int(page_size)
        self.n_outputs = int(n_outputs)
        self.device = torch.device(device)
        # words [0, P) are the fp32 scores, word P the token id; -1 matches no
        # token id, so a slot never written fails every read.
        self.packed_rows = torch.full(
            (self.num_slots, _packed_row_words(self.n_outputs)),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        self._scores = self.packed_rows.view(torch.float32)[:, : self.n_outputs]
        self._token_ids = self.packed_rows[:, self.n_outputs]

    @property
    def row_bytes(self) -> int:
        return self.packed_rows.shape[1] * self.packed_rows.element_size()

    def nbytes(self) -> int:
        return self.packed_rows.numel() * self.packed_rows.element_size()

    def write(
        self, *, slots: torch.Tensor, scores: torch.Tensor, token_ids: torch.Tensor
    ) -> None:
        """Store row ``r``'s output scores and token id at KV slot ``slots[r]``;
        only DISCARD_SLOT may repeat."""
        slots = slots.to(torch.int64)
        torch._assert_async(
            ((slots >= 0) & (slots < self.num_slots)).all(),
            "probe slot write outside the KV slot range",
        )
        self._scores.index_copy_(0, slots, scores.to(torch.float32))
        self._token_ids.index_copy_(0, slots, token_ids.to(torch.int32))

    def gather(
        self, *, slots: torch.Tensor, expected_token_ids: torch.Tensor
    ) -> torch.Tensor:
        """Output scores ``[R, P]`` at ``slots``, which must hold these token ids."""
        slots = slots.to(torch.int64)
        torch._assert_async(
            ((slots > DISCARD_SLOT) & (slots < self.num_slots)).all(),
            "probe slot gather outside the KV slot range",
        )
        stored = self._token_ids.index_select(0, slots)
        torch._assert_async(
            (stored == expected_token_ids.to(torch.int32)).all(),
            "probe output scores do not belong to the reused prefix: a path filled "
            "these KV slots without the probe forward",
        )
        return self._scores.index_select(0, slots)
