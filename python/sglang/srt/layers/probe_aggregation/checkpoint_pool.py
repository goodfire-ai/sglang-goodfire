# SPDX-License-Identifier: Apache-2.0
"""Sparse GPU fold-state checkpoint pool for prefix-cache resume without replay.

Each checkpoint slot stores one contiguous packed row:
  - ``state_width`` FP32 values of the probe fold state,
  - padded to 8-byte alignment,
  - 2 int64 guard values ``(prefix_len, last_token_id)`` so stale or unwritten
    slots fail closed on load.

On hybrid SSM models (Kimi K3.1, Qwen3.8), the pool mirrors ``MambaPool`` 1-to-1
by slot ID and registers as a slot sibling so clears, copies, CPU snapshots, and
int8 checkpoint transfers stay synchronized automatically.

On pure-attention models, slots mirror KV pages 1-to-1 (``kv_slot // page_size``)
so KV page eviction and HiCache manage checkpoints natively.
"""

from __future__ import annotations

from typing import Optional

import torch

# Slot 0 is reserved as a discard write target (matches MambaSlotAllocator and
# KV page 0 padding). Valid checkpoint slots are [1, num_slots - 1].
DISCARD_CKPT_SLOT = 0


def _checkpoint_row_layout(state_width: int) -> tuple[int, int]:
    """``(guard_word_offset, total_int32_words)`` with 8-byte alignment."""
    guard_word_offset = (int(state_width) + 1) & ~1
    return guard_word_offset, guard_word_offset + 4


def _alloc_packed_rows(
    num_slots: int, state_width: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate ``packed_rows [num_slots, row_words]`` int32 with guards = -1."""
    guard_offset, row_words = _checkpoint_row_layout(state_width)
    packed = torch.zeros((num_slots, row_words), dtype=torch.int32, device=device)
    states = packed.view(torch.float32)[:, :state_width]
    guards = packed[:, guard_offset:].view(torch.int64)
    guards.fill_(-1)
    return packed, states, guards


def _get_masked_write_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def _masked_write_ckpt_kernel(
        slots_ptr,
        states_ptr,
        prefix_lens_ptr,
        last_tokens_ptr,
        dst_states_ptr,
        dst_guards_ptr,
        src_state_stride,
        dst_state_stride,
        dst_guard_stride,
        state_width,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        slot = tl.load(slots_ptr + row).to(tl.int64)
        # Skip DISCARD_CKPT_SLOT (<= 0) without touching state HBM.
        if slot <= 0:
            return
        col_block = tl.program_id(1)
        offs = col_block * BLOCK + tl.arange(0, BLOCK)
        mask = offs < state_width
        vals = tl.load(
            states_ptr + row.to(tl.int64) * src_state_stride + offs, mask=mask
        )
        tl.store(dst_states_ptr + slot * dst_state_stride + offs, vals, mask=mask)
        if col_block == 0:
            pl = tl.load(prefix_lens_ptr + row).to(tl.int64)
            lt = tl.load(last_tokens_ptr + row).to(tl.int64)
            tl.store(dst_guards_ptr + slot * dst_guard_stride, pl)
            tl.store(dst_guards_ptr + slot * dst_guard_stride + 1, lt)

    return _masked_write_ckpt_kernel


_MASKED_WRITE_KERNEL = None


class ProbeCheckpointPool:
    """Sparse GPU pool of probe fold checkpoints."""

    def __init__(
        self,
        *,
        num_slots: int,
        state_width: int,
        device: torch.device | str,
        int8_ckpt_num_slots: Optional[int] = None,
    ) -> None:
        self.num_slots = int(num_slots)
        self.state_width = int(state_width)
        self.device = torch.device(device)
        self.guard_word_offset, self.row_words = _checkpoint_row_layout(
            self.state_width
        )
        self.packed_rows, self._states, self._guards = _alloc_packed_rows(
            self.num_slots, self.state_width, self.device
        )
        # Optional mirror for MambaCheckpointPool (--enable-int8-mamba-checkpoint).
        # Probe checkpoints always stay FP32.
        self.int8_ckpt_rows: Optional[torch.Tensor] = None
        self._int8_states: Optional[torch.Tensor] = None
        self._int8_guards: Optional[torch.Tensor] = None
        if int8_ckpt_num_slots is not None:
            (
                self.int8_ckpt_rows,
                self._int8_states,
                self._int8_guards,
            ) = _alloc_packed_rows(
                int(int8_ckpt_num_slots), self.state_width, self.device
            )

    @property
    def row_bytes(self) -> int:
        return self.row_words * 4

    @property
    def hicache_device_rows(self) -> torch.Tensor:
        """The device tensor HiCache backs up and loads back."""
        if self.int8_ckpt_rows is not None:
            return self.int8_ckpt_rows
        return self.packed_rows

    def nbytes(self) -> int:
        total = self.packed_rows.numel() * self.packed_rows.element_size()
        if self.int8_ckpt_rows is not None:
            total += self.int8_ckpt_rows.numel() * self.int8_ckpt_rows.element_size()
        return total

    def write(
        self,
        *,
        slots: torch.Tensor,
        states: torch.Tensor,
        prefix_lens: torch.Tensor,
        last_token_ids: torch.Tensor,
    ) -> None:
        """Write ``states [K, state_width]`` and ``(prefix_lens, last_token_ids)``
        into ``slots [K]``, skipping ``slot <= DISCARD_CKPT_SLOT`` on device."""
        k = int(slots.numel())
        if k == 0:
            return
        slots = slots.to(torch.int64).contiguous()
        slots = torch.where(slots < 0, DISCARD_CKPT_SLOT, slots)
        torch._assert_async(
            (slots < self.num_slots).all(),
            "probe checkpoint write outside the checkpoint pool range",
        )
        states_f32 = states.to(torch.float32).contiguous()
        prefix64 = prefix_lens.to(torch.int64).contiguous()
        last64 = last_token_ids.to(torch.int64).contiguous()
        if self.device.type == "cuda":
            global _MASKED_WRITE_KERNEL
            if _MASKED_WRITE_KERNEL is None:
                _MASKED_WRITE_KERNEL = _get_masked_write_kernel()
            import triton

            block = 1024
            grid = (k, max(1, triton.cdiv(self.state_width, block)))
            _MASKED_WRITE_KERNEL[grid](
                slots,
                states_f32,
                prefix64,
                last64,
                self._states,
                self._guards,
                states_f32.stride(0),
                self._states.stride(0),
                self._guards.stride(0),
                self.state_width,
                BLOCK=block,
            )
            return
        valid = slots > DISCARD_CKPT_SLOT
        if not bool(valid.any()):
            return
        v_slots = slots[valid]
        self._states.index_copy_(0, v_slots, states_f32[valid])
        guards = torch.stack((prefix64[valid], last64[valid]), dim=1)
        self._guards.index_copy_(0, v_slots, guards)

    def load(
        self,
        *,
        slots: torch.Tensor,
        expected_prefix_lens: torch.Tensor,
        expected_last_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Load ``[K, state_width]`` fold states at ``slots``, failing closed if
        the stored ``(prefix_len, last_token_id)`` guard does not match."""
        slots = slots.to(torch.int64)
        torch._assert_async(
            ((slots > DISCARD_CKPT_SLOT) & (slots < self.num_slots)).all(),
            "probe checkpoint load outside the checkpoint pool range",
        )
        stored = self._guards.index_select(0, slots)
        expected = torch.stack(
            (
                expected_prefix_lens.to(torch.int64),
                expected_last_token_ids.to(torch.int64),
            ),
            dim=1,
        )
        torch._assert_async(
            (stored == expected).all(),
            "probe checkpoint guard mismatch: checkpoint slot does not match "
            "the reused prefix (prefix_len, last_token_id)",
        )
        return self._states.index_select(0, slots)

    # ---- MambaPool.register_slot_state protocol ----

    def reset_slots(self, indices: torch.Tensor) -> None:
        idx = indices.to(torch.int64)
        self._guards.index_fill_(0, idx, -1)

    def copy_slots(self, src_indices: torch.Tensor, dst_indices: torch.Tensor) -> None:
        src = src_indices.to(torch.int64)
        dst = dst_indices.to(torch.int64)
        self.packed_rows.index_copy_(0, dst, self.packed_rows.index_select(0, src))

    def get_cpu_slots(self, indices: torch.Tensor) -> torch.Tensor:
        return self.packed_rows.index_select(0, indices.to(torch.int64)).to(
            "cpu", non_blocking=True
        )

    def load_cpu_slots(self, data: torch.Tensor, indices: torch.Tensor) -> None:
        if data.is_cpu and self.device.type == "cuda" and not data.is_pinned():
            data = data.pin_memory()
        self.packed_rows.index_copy_(
            0, indices.to(torch.int64), data.to(self.device, non_blocking=True)
        )

    def iter_transfer_state_entries(self):
        # HiCache transfers run through the driver-only PoolName.PROBE_CKPT sidecar
        # so non-driver TP ranks allocate zero host/storage bytes.
        return ()

    # ---- MambaCheckpointPool sibling protocol (--enable-int8-mamba-checkpoint) ----

    def store_from_active(
        self, active_slots: torch.Tensor, ckpt_slots: torch.Tensor
    ) -> None:
        assert self.int8_ckpt_rows is not None
        src = active_slots.reshape(-1).to(torch.int64)
        dst = ckpt_slots.reshape(-1).to(torch.int64)
        self.int8_ckpt_rows.index_copy_(0, dst, self.packed_rows.index_select(0, src))

    def load_to_active(
        self, ckpt_slots: torch.Tensor, active_slots: torch.Tensor
    ) -> None:
        assert self.int8_ckpt_rows is not None
        src = ckpt_slots.reshape(-1).to(torch.int64)
        dst = active_slots.reshape(-1).to(torch.int64)
        self.packed_rows.index_copy_(0, dst, self.int8_ckpt_rows.index_select(0, src))
