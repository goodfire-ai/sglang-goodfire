"""HiCache probe rows & checkpoints across TP ranks: host-pool pages/indices,
output-rank-only storage I/O, cross-rank MIN hit agreement, and PROBE_CKPT L3
sidecar prefetch acks (CPU-only, two simulated TP ranks over HiCacheFile)."""

from __future__ import annotations

import os
import sys
import threading
from queue import Queue
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.srt.layers.probe_aggregation.checkpoint_pool import ProbeCheckpointPool
from sglang.srt.layers.probe_aggregation.slot_scores import ProbeOutputScores
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    PrefetchOperation,
    StorageOperation,
)
from sglang.srt.mem_cache.kv_cache_builder import register_hicache_probe_rows
from sglang.srt.mem_cache.pool_host import HostPoolGroup, PoolEntry
from sglang.srt.mem_cache.pool_host import base as pool_host_base
from sglang.srt.mem_cache.pool_host.probe import (
    ProbeHostRows,
    build_probe_pool_entry,
    probe_layer_mapper,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.mem_cache.utils import get_hash_str
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_PAGE, _SLOTS, _PAGES, _KV_WORDS, _N_OUTPUTS, _ROW_WORDS = 4, 32, 4, 6, 3, 4
_TOKENS = list(range(100, 100 + _PAGES * _PAGE))
_HASHES = get_hash_str(_TOKENS, None, page_size=_PAGE)
_HOST_INDICES = torch.arange(_PAGES * _PAGE, dtype=torch.int64)


def _slot_scores() -> ProbeOutputScores:
    return ProbeOutputScores(kv_token_capacity=16, page_size=_PAGE, n_outputs=_N_OUTPUTS, device="cpu")


class _StubHostPool:
    """Minimal int32 page/slot host pool stand-in for KV or Mamba sidecar tests."""

    device = "cpu"
    can_use_write_back_jit = False

    def __init__(self, *, layout: str, page_size: int, size: int, words: int) -> None:
        self.layout, self.page_size, self.size, self.logical_size = layout, page_size, size, size
        self.size_per_token, self._words = words * 4, words
        self.data = torch.zeros((size, words), dtype=torch.int32)

    def get_dummy_flat_data_page(self) -> torch.Tensor:
        return torch.empty(self.page_size * self._words, dtype=torch.int32)

    def get_data_page(self, index: int, flat: bool = True) -> torch.Tensor:
        if self.page_size == 1:
            return self.data[index].clone()
        return self.data[index : index + self.page_size].flatten()

    def set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
        if self.page_size == 1:
            self.data[index] = data_page.view(torch.int32)
        else:
            self.data[index : index + self.page_size] = data_page.view(torch.int32).reshape(self.page_size, self._words)


def _kv_pool() -> _StubHostPool:
    return _StubHostPool(layout="layer_first", page_size=_PAGE, size=_SLOTS, words=_KV_WORDS)


class _Rank:
    """One simulated TP rank: HybridCacheController, host pools, and HiCacheFile."""

    def __init__(self, *, storage_dir: os.PathLike, tp_rank: int, is_mla: bool) -> None:
        self.kv = _kv_pool()
        ctrl = HybridCacheController.__new__(HybridCacheController)
        ctrl.mem_pool_host = HostPoolGroup([
            PoolEntry(name=PoolName.KV, host_pool=self.kv, device_pool=None, layer_mapper=lambda i: i, is_primary_index_anchor=True)
        ])
        ctrl.page_size = _PAGE
        ctrl.extra_host_mem_release_queues = {}
        ctrl.prefetch_sync_queue = Queue()
        ctrl.storage_stop_event = threading.Event()
        ctrl.storage_host_pool = self.kv
        ctrl.page_set_func = ctrl._generic_page_set
        ctrl.page_get_func = self._read_kv_pages
        ctrl.storage_backend_type = "file"
        cfg = HiCacheStorageConfig(
            tp_rank=tp_rank, tp_size=2, pp_rank=0, pp_size=1, attn_cp_rank=0, attn_cp_size=1,
            is_mla_model=is_mla, enable_storage_metrics=False, is_page_first_layout=False, model_name="probe-ranks",
        )
        ctrl.storage_config = cfg
        with mock.patch.dict(os.environ, {"SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR": str(storage_dir)}):
            ctrl.storage_backend = HiCacheFile(cfg)
        ctrl.enable_storage = True
        self.controller = ctrl
        tree = UnifiedRadixCache.__new__(UnifiedRadixCache)
        tree.cache_controller, tree.sidecar_pool_specs = ctrl, []
        self.tree = tree

    def _read_kv_pages(self, operation, hashes, host_indices, extra_info) -> int:
        pages = self.controller.storage_backend.batch_get(hashes, [self.kv.get_dummy_flat_data_page() for _ in hashes])
        for i, page in enumerate(pages):
            if page is None:
                return i
            self.kv.set_from_flat_data_page(int(host_indices[i * _PAGE]), page)
        return len(hashes)

    @property
    def probe(self) -> ProbeHostRows:
        return self.controller.mem_pool_host.entry_map[PoolName.PROBE].host_pool


def _probe_transfer() -> PoolTransfer:
    return PoolTransfer(name=PoolName.PROBE, hit_policy=PoolHitPolicy.ALL_PAGES, indices_from_pool=PoolName.KV)


@pytest.fixture(autouse=True)
def _ample_host_memory():
    with mock.patch.object(pool_host_base, "available_host_memory_bytes", return_value=64 << 30):
        yield


def _ranks(storage_dir: os.PathLike, *, is_mla: bool) -> tuple[_Rank, _Rank]:
    ranks = tuple(_Rank(storage_dir=storage_dir, tp_rank=r, is_mla=is_mla) for r in (0, 1))
    register_hicache_probe_rows(tree_cache=ranks[0].tree, slot_scores=_slot_scores())
    register_hicache_probe_rows(tree_cache=ranks[1].tree, slot_scores=None)
    for rank in ranks:
        rank.kv.data.copy_(torch.arange(_SLOTS * _KV_WORDS).view(_SLOTS, -1))
    ranks[0].probe.rows.copy_(torch.arange(_SLOTS * _ROW_WORDS, dtype=torch.int32).view(_SLOTS, -1))
    return ranks


def _backup(rank: _Rank, extra_transfers: list[PoolTransfer] = ()) -> None:
    rank.controller._page_backup(
        StorageOperation(_HOST_INDICES, _TOKENS, hash_value=list(_HASHES), pool_transfers=[_probe_transfer(), *extra_transfers])
    )


def _prefetch_op(extra_transfers: list[PoolTransfer] = ()) -> PrefetchOperation:
    return PrefetchOperation(SimpleNamespace(rid="r"), _TOKENS, pool_transfers=[_probe_transfer(), *extra_transfers])


def _probe_files(storage_dir: os.PathLike) -> list[str]:
    return sorted(f for f in os.listdir(storage_dir) if ".probe" in f)


def test_rows_round_trip_unsorted_and_storage_pages():
    device = _slot_scores()
    slots = torch.tensor([4, 5, 6, 9])
    device.write(slots=slots, scores=torch.arange(12, dtype=torch.float32).view(4, 3), token_ids=torch.tensor([11, 12, 13, 14]))
    pool = ProbeHostRows(device_rows=device, num_host_slots=_SLOTS, page_size=_PAGE)
    assert (pool.size_per_token, pool.row_words) == (device.row_bytes, _ROW_WORDS)
    host = torch.tensor([8, 9, 10, 11])
    pool.backup_from_device_all_layer_physical(device, host, slots, "kernel")
    assert torch.equal(pool.rows[host], device.packed_rows[slots])
    assert (pool.rows[:8, _N_OUTPUTS] == -1).all()
    loaded = torch.tensor([12, 13, 14, 15])
    pool.load_to_device_per_layer_physical(device, host, loaded, 0, "kernel")
    assert torch.equal(
        device.gather(slots=loaded, expected_token_ids=torch.tensor([11, 12, 13, 14])),
        torch.arange(12, dtype=torch.float32).view(4, 3),
    )
    # Direct backend with unsorted host indices.
    unsorted = torch.tensor([30, 2, 17], dtype=torch.int32)
    pool.backup_from_device_all_layer_physical(device, unsorted, torch.tensor([4, 6, 9]), "direct")
    assert pool.rows[[30, 2, 17], _N_OUTPUTS].tolist() == [11, 13, 14]
    # Storage page slicing and round-trip.
    pool.rows.copy_(torch.arange(_SLOTS * _ROW_WORDS, dtype=torch.int32).view(_SLOTS, -1))
    page = pool.get_data_page(8)
    assert page.shape == (_PAGE * _ROW_WORDS,) and pool.get_dummy_flat_data_page().shape == page.shape
    assert torch.equal(page.view(_PAGE, _ROW_WORDS), pool.rows[8:12])
    pool.set_from_flat_data_page(20, page.clone())
    assert torch.equal(pool.rows[20:24], pool.rows[8:12])


def test_layer_mapper_and_rowless_pool_invariants():
    assert probe_layer_mapper(0) == 0 and [probe_layer_mapper(i) for i in range(1, 5)] == [None] * 4
    pool = ProbeHostRows(device_rows=_slot_scores(), num_host_slots=_SLOTS, page_size=_PAGE)
    idx = torch.arange(2)
    with pytest.raises(AssertionError):
        pool.load_to_device_per_layer_physical(pool.device_rows, idx, idx, 1, "kernel")
    with pytest.raises(AssertionError):
        pool.load_to_device_per_layer_physical(pool.device_rows, idx, idx, 0, "kernel", is_draft=True)
    # Rowless pool allocates/copies nothing and refuses alloc/free/get_data_page.
    rowless = ProbeHostRows(device_rows=None, num_host_slots=_SLOTS, page_size=_PAGE)
    assert not rowless.holds_rows and (rowless.nbytes(), rowless.size_per_token, rowless.available_size()) == (0, 0, 0)
    assert rowless.logical_size == _SLOTS
    p_idx = torch.arange(_PAGE, dtype=torch.int64)
    rowless.backup_from_device_all_layer_physical(None, p_idx, p_idx, "kernel")
    rowless.load_to_device_per_layer_physical(None, p_idx, p_idx, 0, "kernel")
    with pytest.raises(RuntimeError, match="KV pool's host indices"):
        rowless.alloc(_PAGE)
    with pytest.raises(RuntimeError, match="KV pool's host indices"):
        rowless.free(p_idx)
    with pytest.raises(AssertionError, match="without probe rows"):
        rowless.get_data_page(0)


def test_entry_follows_kv_host_indices():
    group = HostPoolGroup([
        PoolEntry(name=PoolName.KV, host_pool=_kv_pool(), device_pool=None, layer_mapper=lambda i: i, is_primary_index_anchor=True)
    ])
    spec, entry = build_probe_pool_entry(host_group=group, slot_scores=None)
    assert (spec.pool_name, spec.indices_from_pool, spec.hit_policy) == (PoolName.PROBE, PoolName.KV, PoolHitPolicy.ALL_PAGES)
    assert (entry.host_pool.logical_size, entry.host_pool.page_size) == (group.logical_size, group.page_size)
    group.add_entry(entry)
    transfer = _probe_transfer()
    host, device = torch.arange(4), torch.arange(10, 14)
    group.resolve_host_transfers([transfer], primary_device_indices=device, primary_host_indices=host)
    assert transfer.host_indices is host and transfer.device_indices is device


def test_every_rank_registers_same_pool_structure_and_prefetch_acks(tmp_path):
    rows, rowless = _ranks(tmp_path, is_mla=False)
    assert rows.probe.holds_rows and not rowless.probe.holds_rows
    assert rows.tree.sidecar_pool_specs == rowless.tree.sidecar_pool_specs
    assert list(rows.controller.extra_host_mem_release_queues) == list(rowless.controller.extra_host_mem_release_queues)
    for attr in ("can_use_write_back_jit", "supports_per_pool_backup_indices"):
        assert getattr(rows.controller.mem_pool_host, attr) == getattr(rowless.controller.mem_pool_host, attr)
    assert sorted(rows.controller.mem_pool_host.entry_map) == sorted(rowless.controller.mem_pool_host.entry_map)
    for rank in (rows, rowless):
        op = _prefetch_op()
        op.hash_value = list(_HASHES)
        rank.controller._page_transfer_sidecar(op, _PAGES)
        assert rank.controller.prefetch_sync_queue.qsize() == 1


@pytest.mark.parametrize("is_mla", [False, True])
def test_rank_without_rows_skips_writes_and_cross_rank_min_agrees(tmp_path, is_mla):
    rows, rowless = _ranks(tmp_path, is_mla=is_mla)
    _backup(rowless)
    assert _probe_files(tmp_path) == []
    _backup(rows)
    assert len(_probe_files(tmp_path)) == _PAGES
    full = _PAGES * _PAGE
    assert [r.controller._storage_hit_query(_prefetch_op())[1] for r in (rows, rowless)] == [full, full]
    missing = [f for f in _probe_files(tmp_path) if f.startswith(_HASHES[2])]
    assert len(missing) == 1
    os.remove(os.path.join(tmp_path, missing[0]))
    rows.controller.storage_backend.metadata_cache = None
    hits = [r.controller._storage_hit_query(_prefetch_op())[1] for r in (rows, rowless)]
    assert hits == [2 * _PAGE, full] and min(hits) == 2 * _PAGE


def test_rank_without_rows_skips_reads_and_wrong_width_is_miss(tmp_path):
    rows, rowless = _ranks(tmp_path, is_mla=True)
    _backup(rows)
    expected = rows.probe.rows[_HOST_INDICES].clone()
    rows.probe.rows.fill_(-1)
    for rank in (rows, rowless):
        with mock.patch.object(
            rank.controller.storage_backend, "batch_get_v2", wraps=rank.controller.storage_backend.batch_get_v2
        ) as batch_get:
            hits = rank.controller._page_transfer_kv_batch(
                _prefetch_op(), list(_HASHES), _HOST_INDICES, SimpleNamespace(prefix_keys=None), [_probe_transfer()]
            )
        assert hits == _PAGES and batch_get.call_count == (1 if rank is rows else 0)
    assert torch.equal(rows.probe.rows[_HOST_INDICES], expected)
    # A probe page of another width causes a miss on that page.
    name = [f for f in _probe_files(tmp_path) if f.startswith(_HASHES[1])][0]
    torch.zeros(_PAGE * 2, dtype=torch.int32).numpy().tofile(os.path.join(tmp_path, name))
    hits = rows.controller._page_transfer_kv_batch(
        _prefetch_op(), list(_HASHES), _HOST_INDICES, SimpleNamespace(prefix_keys=None), [_probe_transfer()]
    )
    assert hits == 1


def test_unsupported_backends_and_non_writer_rank_refused(tmp_path):
    rank = _Rank(storage_dir=tmp_path, tp_rank=0, is_mla=True)
    rank.controller.storage_backend_type = "mooncake"
    with pytest.raises(ValueError, match="does not carry probe score rows"):
        register_hicache_probe_rows(tree_cache=rank.tree, slot_scores=_slot_scores())

    non_writer = _Rank(storage_dir=tmp_path, tp_rank=1, is_mla=True)
    with pytest.raises(ValueError, match="not this storage backend's writer"):
        register_hicache_probe_rows(tree_cache=non_writer.tree, slot_scores=_slot_scores())

    # Runtime attach of an unsupported backend detaches cleanly.
    r0, _ = _ranks(tmp_path, is_mla=True)
    ctrl = r0.controller
    ctrl.host_memory_mode, ctrl.pp_group = "cache", None

    def _base_attach(*, storage_backend, **kwargs):
        ctrl.storage_backend_type = storage_backend

    with (
        mock.patch("sglang.srt.managers.cache_controller.HiCacheController.attach_storage_backend", side_effect=_base_attach),
        mock.patch.object(ctrl, "detach_storage_backend") as detach,
    ):
        with pytest.raises(ValueError, match="does not carry probe score rows"):
            ctrl.attach_storage_backend(storage_backend="mooncake")
    detach.assert_called_once_with()


def test_probe_ckpt_sidecar_prefetch_ack_follows_holder_rank(tmp_path):
    """Non-driver ranks skip PROBE_CKPT storage reads without zeroing cross-rank MIN."""
    ranks = tuple(_Rank(storage_dir=tmp_path, tp_rank=r, is_mla=True) for r in (0, 1))
    for rank in ranks:
        mamba = _StubHostPool(layout="page_first_direct", page_size=1, size=8, words=4)
        mamba.data.copy_(torch.arange(mamba.size * 4, dtype=torch.int32).view(-1, 4))
        rank.controller.mem_pool_host.add_entry(
            PoolEntry(name=PoolName.MAMBA, host_pool=mamba, device_pool=None, layer_mapper=lambda i: i)
        )
        rank.controller.storage_backend.register_mem_host_pool_v2(mamba, PoolName.MAMBA)
    ckpt_pool = ProbeCheckpointPool(num_slots=8, state_width=4, device="cpu")
    register_hicache_probe_rows(tree_cache=ranks[0].tree, slot_scores=_slot_scores(), checkpoint_pool=ckpt_pool)
    register_hicache_probe_rows(tree_cache=ranks[1].tree, slot_scores=None, checkpoint_pool=None)
    ckpt_host = ranks[0].controller.mem_pool_host.entry_map[PoolName.PROBE_CKPT].host_pool
    ckpt_host.rows[2].copy_(torch.arange(ckpt_host.row_words, dtype=torch.int32))

    def _sidecars():
        return [
            PoolTransfer(name=PoolName.MAMBA, host_indices=torch.tensor([2], dtype=torch.int64), hit_policy=PoolHitPolicy.TRAILING_PAGES, keys=[_HASHES[-1]]),
            PoolTransfer(name=PoolName.PROBE_CKPT, hit_policy=PoolHitPolicy.TRAILING_PAGES, indices_from_pool=PoolName.MAMBA),
        ]

    for rank in ranks:
        _backup(rank, _sidecars())

    def _prefetch_hits():
        hits = []
        for rank in ranks:
            op = _prefetch_op(_sidecars())
            op.hash_value = list(_HASHES)
            rank.controller._page_transfer_sidecar(op, _PAGES)
            hits.append(rank.controller.prefetch_sync_queue.get_nowait().pool_hits)
        return hits

    ckpt_host.rows[2].fill_(-1)
    r0, r1 = _prefetch_hits()
    assert (r0[PoolName.MAMBA], r1[PoolName.MAMBA]) == (1, 1)
    assert (r0[PoolName.PROBE_CKPT], r1[PoolName.PROBE_CKPT]) == (1, 1)
    assert torch.equal(ckpt_host.rows[2], torch.arange(ckpt_host.row_words, dtype=torch.int32))

    # Fail-closed: removing .probe_ckpt makes rank 0 report 0 so cross-rank MIN is 0.
    ckpt_files = [f for f in os.listdir(tmp_path) if ".probe_ckpt" in f]
    assert len(ckpt_files) == 1
    os.remove(os.path.join(tmp_path, ckpt_files[0]))
    r0, r1 = _prefetch_hits()
    assert (r0[PoolName.PROBE_CKPT], r1[PoolName.PROBE_CKPT]) == (0, 1)
    assert min(r0[PoolName.PROBE_CKPT], r1[PoolName.PROBE_CKPT]) == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
