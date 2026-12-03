# SPDX-License-Identifier: Apache-2.0
"""Probe score rows in HiCache's host and storage tiers: the PROBE sidecar pool
rides the KV host indices, and only the folding rank's pool holds rows."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    SidecarPoolSpec,
)

if TYPE_CHECKING:
    from sglang.srt.layers.probe_aggregation.slot_scores import ProbeOutputScores
    from sglang.srt.mem_cache.pool_host.group import HostPoolGroup, PoolEntry

logger = logging.getLogger(__name__)

# Backends that use the generic page path this pool implements; ones that
# register host buffers or read zero-copy would need their own metadata.
PROBE_ROW_STORAGE_BACKENDS = ("file",)


def probe_layer_mapper(layer_id: int) -> Optional[int]:
    """The rows load with transfer layer 0, before every layer event a forward
    waits on, so the fold after that forward reads loaded rows."""
    return 0 if layer_id == 0 else None


class ProbeHostRows:
    """Host copy of ``ProbeOutputScores`` rows, one per KV host slot; without
    ``device_rows`` (a rank that does not fold) its copies do nothing."""

    layer_num = 1
    dcp_size = 1
    shared_allocation_domain = None
    stores_page_envelope = False
    storage_format_tag = None
    # moves its own rows; never puts the KV on the staged write-back path.
    can_use_write_back_jit = False
    device = "cpu"
    dtype = torch.int32

    def __init__(
        self,
        *,
        device_rows: Optional[ProbeOutputScores],
        num_host_slots: int,
        page_size: int,
        layout: str = "layer_first",
    ) -> None:
        self.device_rows = device_rows
        self.size = int(num_host_slots)
        self.page_size = int(page_size)
        self.layout = layout
        self.holds_rows = device_rows is not None
        self.row_words = int(device_rows.packed_rows.shape[1]) if self.holds_rows else 0
        self.size_per_token = device_rows.row_bytes if self.holds_rows else 0
        pin_memory = self.holds_rows and device_rows.device.type == "cuda"
        self._transfer_rows = None
        if pin_memory:
            from sgl_kernel.kvcacheio import transfer_kv_per_layer_mla

            self._transfer_rows = transfer_kv_per_layer_mla
        if self.holds_rows:
            from sglang.srt.mem_cache.pool_host.base import host_memory_preflight

            # allocated after the KV host pools, which checked only their own.
            requested, available = host_memory_preflight(
                [self.size * self.size_per_token]
            )
            if requested > available:
                raise ValueError(
                    f"Not enough host memory for the probe host rows: requesting "
                    f"{requested / 1e9:.2f} GB ({self.size} slots x "
                    f"{self.size_per_token} bytes) but only {available / 1e9:.2f} "
                    "GB are free. Reduce the size of the hierarchical cache."
                )
        # -1 token ids: a host slot never backed up fails the prompt-gather check.
        self.rows = torch.full(
            (self.size if self.holds_rows else 0, self.row_words),
            -1,
            dtype=torch.int32,
            pin_memory=pin_memory,
        )

    @property
    def logical_size(self) -> int:
        return self.size

    def nbytes(self) -> int:
        return self.rows.numel() * self.rows.element_size()

    # ---- allocation: the pool rides the KV host indices ----

    def alloc(self, need_size: int):
        raise RuntimeError("the probe host pool uses the KV pool's host indices")

    def free(self, indices: torch.Tensor) -> int:
        raise RuntimeError("the probe host pool uses the KV pool's host indices")

    def available_size(self) -> int:
        return 0

    def clear(self) -> None:
        """No slots to free; a freed host slot is rewritten before it is read."""

    def destroy(self) -> None:
        """Torch frees the rows; nothing is registered with the device."""

    # ---- L2: device <-> host ----

    def prepare_transfer_indices(
        self, host_indices: torch.Tensor, device_indices: torch.Tensor, io_backend
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return host_indices, device_indices

    def backup_from_device_all_layer_physical(
        self,
        device_pool: Optional[ProbeOutputScores],
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        io_backend: str,
    ) -> None:
        assert device_pool is self.device_rows
        if not self.holds_rows:
            return
        self._copy_rows(
            src=device_pool.packed_rows,
            src_indices=device_indices,
            dst=self.rows,
            dst_indices=host_indices,
        )

    def load_to_device_per_layer_physical(
        self,
        device_pool: Optional[ProbeOutputScores],
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        layer_id: int,
        io_backend: str,
        *,
        is_draft: bool = False,
    ) -> None:
        assert device_pool is self.device_rows
        assert layer_id == 0 and not is_draft, (layer_id, is_draft)
        if not self.holds_rows:
            return
        self._copy_rows(
            src=self.rows,
            src_indices=host_indices,
            dst=device_pool.packed_rows,
            dst_indices=device_indices,
        )

    def _copy_rows(
        self,
        *,
        src: torch.Tensor,
        src_indices: torch.Tensor,
        dst: torch.Tensor,
        dst_indices: torch.Tensor,
    ) -> None:
        """``dst[dst_indices] = src[src_indices]``; an index outside its tier
        is a bug (a device-side assert), never a silent skip."""
        if src_indices.numel() == 0:
            return
        # the KV transfer may keep its indices on the host, but the row kernel
        # reads them on the device; CPU device rows (tests) copy on the host.
        index_device = (
            self.device_rows.device
            if self._transfer_rows is not None
            else torch.device("cpu")
        )
        src_indices = src_indices.to(index_device, torch.int64, non_blocking=True)
        dst_indices = dst_indices.to(index_device, torch.int64, non_blocking=True)
        torch._assert_async(
            (
                (src_indices >= 0)
                & (src_indices < src.shape[0])
                & (dst_indices >= 0)
                & (dst_indices < dst.shape[0])
            ).all(),
            "probe row transfer outside the slot range",
        )
        if self._transfer_rows is None:
            dst.index_copy_(0, dst_indices, src.index_select(0, src_indices))
            return
        self._transfer_rows(
            src=src,
            dst=dst,
            src_indices=src_indices,
            dst_indices=dst_indices,
            item_size=self.size_per_token,
        )

    # ---- L3: host <-> storage, one page of page_size rows per object ----

    def _page_rows(self, index: int) -> torch.Tensor:
        assert self.holds_rows, "probe storage page IO on a rank without probe rows"
        index = int(index)
        return self.rows[index : index + self.page_size]

    def get_data_page(self, index: int, flat: bool = True) -> torch.Tensor:
        page = self._page_rows(index)
        return page.reshape(-1) if flat else page

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        assert self.holds_rows, "probe storage page IO on a rank without probe rows"
        return torch.empty(self.page_size * self.row_words, dtype=torch.int32)

    def set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
        # the file backend refuses an object of another size before this.
        self._page_rows(index).copy_(
            data_page.contiguous()
            .view(torch.int32)
            .reshape(self.page_size, self.row_words)
        )


def _check_probe_anchor_pool(anchor_pool) -> None:
    """The KV host pool's slots must be stable, rank-complete KV indices."""
    from sglang.srt.mem_cache.pool_host.base import HostKVCache
    from sglang.srt.mem_cache.pool_host.page_interleave import (
        PageInterleaveHostPool,
    )

    if isinstance(anchor_pool, PageInterleaveHostPool):
        raise ValueError(
            "--probe-manifest does not support a KV-sharded HiCache "
            "host pool: each rank backs up only the KV rows it owns"
        )
    if (
        isinstance(anchor_pool, HostKVCache)
        and anchor_pool.shared_allocation_domain is not None
    ):
        raise ValueError(
            "--probe-manifest does not support a shared HiCache host "
            "layout: its host slots are not stable KV indices"
        )


def build_probe_pool_entry(
    *, host_group: HostPoolGroup, slot_scores: Optional[ProbeOutputScores]
) -> tuple[SidecarPoolSpec, PoolEntry]:
    """The PROBE sidecar spec and host pool entry for a HiCache host group;
    ``slot_scores`` is None on a rank that does not fold probe scores."""
    from sglang.srt.mem_cache.pool_host.group import PoolEntry

    _check_probe_anchor_pool(host_group.anchor_entry.host_pool)
    pool = ProbeHostRows(
        device_rows=slot_scores,
        num_host_slots=host_group.logical_size,
        page_size=host_group.page_size,
        layout=host_group.layout,
    )
    entry = PoolEntry(
        name=PoolName.PROBE,
        host_pool=pool,
        device_pool=slot_scores,
        layer_mapper=probe_layer_mapper,
    )
    spec = SidecarPoolSpec(
        pool_name=PoolName.PROBE,
        indices_from_pool=PoolName.KV,
        hit_policy=PoolHitPolicy.ALL_PAGES,
    )
    return spec, entry


class ProbeHostCheckpoints:
    """Host copy of ``ProbeCheckpointPool`` rows (fold state + guard).

    On hybrid SSM models, rides ``PoolName.MAMBA`` (1 slot per Mamba host slot,
    ``index_stride = 1``). On pure-attention models with ``stride == page_size``,
    rides ``PoolName.KV`` (1 slot per KV page, ``index_stride = kv_page_size``).
    Without ``device_ckpts`` (non-folding TP ranks), all copies are no-ops.
    """

    layer_num = 1
    dcp_size = 1
    shared_allocation_domain = None
    stores_page_envelope = False
    storage_format_tag = None
    can_use_write_back_jit = False
    device = "cpu"
    dtype = torch.int32

    def __init__(
        self,
        *,
        device_ckpts,
        num_host_slots: int,
        index_stride: int = 1,
        layout: str = "layer_first",
    ) -> None:
        self.device_ckpts = device_ckpts
        self.index_stride = max(1, int(index_stride))
        # Exposed as logical size in the source pool's index units (for page-indexed
        # KV pools this is num_pages * kv_page_size; for MAMBA it is num_host_slots).
        self.num_ckpt_slots = int(num_host_slots)
        self.size = self.num_ckpt_slots * self.index_stride
        self.page_size = self.index_stride
        self.layout = layout
        self.holds_rows = device_ckpts is not None
        self.row_words = int(device_ckpts.row_words) if self.holds_rows else 0
        self.size_per_token = int(device_ckpts.row_bytes) if self.holds_rows else 0
        pin_memory = self.holds_rows and device_ckpts.device.type == "cuda"
        self._transfer_rows = None
        if pin_memory:
            from sgl_kernel.kvcacheio import transfer_kv_per_layer_mla

            self._transfer_rows = transfer_kv_per_layer_mla
        if self.holds_rows:
            from sglang.srt.mem_cache.pool_host.base import host_memory_preflight

            requested, available = host_memory_preflight(
                [self.num_ckpt_slots * self.size_per_token]
            )
            if requested > available:
                raise ValueError(
                    f"Not enough host memory for probe host checkpoints: requesting "
                    f"{requested / 1e9:.2f} GB ({self.num_ckpt_slots} slots x "
                    f"{self.size_per_token} bytes) but only {available / 1e9:.2f} "
                    "GB are free."
                )
        self.rows = torch.zeros(
            (self.num_ckpt_slots if self.holds_rows else 0, self.row_words),
            dtype=torch.int32,
            pin_memory=pin_memory,
        )
        if self.holds_rows:
            self.rows[:, device_ckpts.guard_word_offset :].fill_(-1)

    @property
    def logical_size(self) -> int:
        return self.size

    def nbytes(self) -> int:
        return self.rows.numel() * self.rows.element_size()

    def alloc(self, need_size: int):
        raise RuntimeError(
            "probe host checkpoints share their anchor pool's host indices"
        )

    def free(self, indices: torch.Tensor) -> int:
        raise RuntimeError(
            "probe host checkpoints share their anchor pool's host indices"
        )

    def available_size(self) -> int:
        return 0

    def clear(self) -> None:
        pass

    def destroy(self) -> None:
        pass

    def prepare_transfer_indices(
        self, host_indices: torch.Tensor, device_indices: torch.Tensor, io_backend
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return host_indices, device_indices

    def _to_slot_indices(self, indices: torch.Tensor) -> torch.Tensor:
        if self.index_stride == 1:
            return indices
        return indices[:: self.index_stride] // self.index_stride

    def backup_from_device_all_layer_physical(
        self,
        device_pool,
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        io_backend: str,
    ) -> None:
        assert device_pool is self.device_ckpts
        if not self.holds_rows or host_indices.numel() == 0:
            return
        src = device_pool.hicache_device_rows
        self._copy_rows(
            src=src,
            src_indices=self._to_slot_indices(device_indices),
            dst=self.rows,
            dst_indices=self._to_slot_indices(host_indices),
        )

    def load_to_device_per_layer_physical(
        self,
        device_pool,
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        layer_id: int,
        io_backend: str,
        *,
        is_draft: bool = False,
    ) -> None:
        assert device_pool is self.device_ckpts
        assert layer_id == 0 and not is_draft, (layer_id, is_draft)
        if not self.holds_rows or host_indices.numel() == 0:
            return
        # Load into active packed_rows (on non-quantized Mamba and pure-attention,
        # packed_rows IS the only table; on host-only Mamba load-back, target is
        # always the active request slot in packed_rows).
        dst = device_pool.packed_rows
        self._copy_rows(
            src=self.rows,
            src_indices=self._to_slot_indices(host_indices),
            dst=dst,
            dst_indices=self._to_slot_indices(device_indices),
        )

    def _copy_rows(
        self,
        *,
        src: torch.Tensor,
        src_indices: torch.Tensor,
        dst: torch.Tensor,
        dst_indices: torch.Tensor,
    ) -> None:
        if src_indices.numel() == 0:
            return
        index_device = (
            self.device_ckpts.device
            if self._transfer_rows is not None
            else torch.device("cpu")
        )
        src_indices = src_indices.to(index_device, torch.int64, non_blocking=True)
        dst_indices = dst_indices.to(index_device, torch.int64, non_blocking=True)
        torch._assert_async(
            (
                (src_indices >= 0)
                & (src_indices < src.shape[0])
                & (dst_indices >= 0)
                & (dst_indices < dst.shape[0])
            ).all(),
            "probe checkpoint transfer outside the slot range",
        )
        if self._transfer_rows is None:
            dst.index_copy_(0, dst_indices, src.index_select(0, src_indices))
            return
        self._transfer_rows(
            src=src,
            dst=dst,
            src_indices=src_indices,
            dst_indices=dst_indices,
            item_size=self.size_per_token,
        )

    # ---- L3: host <-> storage, one checkpoint row per object ----

    def _slot_row(self, index: int) -> torch.Tensor:
        assert self.holds_rows, "probe checkpoint storage IO on a rank without checkpoints"
        slot = int(index) // self.index_stride
        return self.rows[slot]

    def get_data_page(self, index: int, flat: bool = True) -> torch.Tensor:
        row = self._slot_row(index)
        return row.reshape(-1) if flat else row.unsqueeze(0)

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        assert self.holds_rows, "probe checkpoint storage IO on a rank without checkpoints"
        return torch.empty(self.row_words, dtype=torch.int32)

    def set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
        self._slot_row(index).copy_(
            data_page.contiguous().view(torch.int32).reshape(self.row_words)
        )


def build_probe_ckpt_pool_entry(
    *,
    host_group: HostPoolGroup,
    checkpoint_pool,
) -> tuple[SidecarPoolSpec, PoolEntry]:
    """The PROBE_CKPT sidecar spec and host pool entry for HiCache, identical on
    every TP rank:
    - Hybrid SSM: rides ``PoolName.MAMBA`` (TRAILING_PAGES).
    - Pure-attention: rides ``PoolName.KV`` (ALL_PAGES, 1 checkpoint per KV page).
    """
    from sglang.srt.mem_cache.pool_host.group import PoolEntry

    mamba_entry = host_group.entry_map.get(PoolName.MAMBA)
    if mamba_entry is not None:
        pool = ProbeHostCheckpoints(
            device_ckpts=checkpoint_pool,
            num_host_slots=mamba_entry.host_pool.size,
            index_stride=1,
            layout=host_group.layout,
        )
        entry = PoolEntry(
            name=PoolName.PROBE_CKPT,
            host_pool=pool,
            device_pool=checkpoint_pool,
            layer_mapper=probe_layer_mapper,
        )
        spec = SidecarPoolSpec(
            pool_name=PoolName.PROBE_CKPT,
            indices_from_pool=PoolName.MAMBA,
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        return spec, entry

    kv_page_size = host_group.page_size
    pool = ProbeHostCheckpoints(
        device_ckpts=checkpoint_pool,
        num_host_slots=host_group.logical_size // kv_page_size,
        index_stride=kv_page_size,
        layout=host_group.layout,
    )
    entry = PoolEntry(
        name=PoolName.PROBE_CKPT,
        host_pool=pool,
        device_pool=checkpoint_pool,
        layer_mapper=probe_layer_mapper,
    )
    spec = SidecarPoolSpec(
        pool_name=PoolName.PROBE_CKPT,
        indices_from_pool=PoolName.KV,
        hit_policy=PoolHitPolicy.ALL_PAGES,
    )
    return spec, entry
