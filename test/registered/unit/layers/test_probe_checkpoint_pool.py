"""Unit tests for ProbeCheckpointPool, ProbeHostCheckpoints, and multi-TP
schema agreement."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from sglang.srt.layers.probe_aggregation.checkpoint_pool import (
    DISCARD_CKPT_SLOT,
    ProbeCheckpointPool,
)
from sglang.srt.layers.probe_aggregation.runtime import ProbeAggregationManager
from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName
from sglang.srt.mem_cache.pool_host import HostPoolGroup, PoolEntry
from sglang.srt.mem_cache.pool_host import base as pool_host_base
from sglang.srt.mem_cache.pool_host.probe import (
    ProbeHostCheckpoints,
    build_probe_ckpt_pool_entry,
)


class _DummyKVHostPool:
    layout, device, can_use_write_back_jit = "layer_first", "cpu", False
    page_size, size, logical_size, size_per_token = 64, 1024, 1024, 32


class TestProbeCheckpointPool(unittest.TestCase):
    def test_write_load_copy_reset_int8_sibling_and_discard_skip(self):
        pool = ProbeCheckpointPool(num_slots=8, state_width=5, device="cpu", int8_ckpt_num_slots=6)
        # 8-byte alignment: 5 -> offset 6, +4 int32 words for 2x int64 guard = 10 words.
        self.assertEqual((pool.guard_word_offset, pool.row_words, pool.row_bytes), (6, 10, 40))

        s1 = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0], [9.0, 9.0, 9.0, 9.0, 9.0]])
        pool.write(
            slots=torch.tensor([2, DISCARD_CKPT_SLOT]),
            states=s1,
            prefix_lens=torch.tensor([64, 128]),
            last_token_ids=torch.tensor([999, 888]),
        )
        self.assertTrue(bool((pool._guards[0] == -1).all() and (pool._states[0] == 0).all()))

        def _assert_slot(slot: int):
            got = pool.load(
                slots=torch.tensor([slot]),
                expected_prefix_lens=torch.tensor([64]),
                expected_last_token_ids=torch.tensor([999]),
            )
            torch.testing.assert_close(got, s1[:1])

        _assert_slot(2)
        pool.copy_slots(torch.tensor([2]), torch.tensor([5]))
        _assert_slot(5)
        pool.store_from_active(torch.tensor([5]), torch.tensor([3]))
        pool.reset_slots(torch.tensor([5]))
        pool.load_to_active(torch.tensor([3]), torch.tensor([4]))
        _assert_slot(4)
        pool.load_cpu_slots(pool.get_cpu_slots(torch.tensor([4])), torch.tensor([6]))
        _assert_slot(6)

    def test_wide_probe_pure_attention_small_page_size(self):
        state_width = 40970
        fake_probe_set = SimpleNamespace(
            intermediate_width=64,
            output_width=1,
            state_width=state_width,
            initial_state=lambda batch: torch.zeros((batch, state_width), dtype=torch.float32),
        )
        manager = ProbeAggregationManager(
            probe_set=fake_probe_set,
            pool_size=2,
            kv_token_capacity=64,
            req_to_token=torch.zeros((2, 64), dtype=torch.int32),
            device="cpu",
            page_size=16,
        )
        self.assertEqual(manager.page_size, 16)
        self.assertEqual(manager.checkpoint_pool.state_width, state_width)
        self.assertEqual(manager.checkpoint_pool.num_slots, (64 + 16) // 16 + 1)

    def test_host_checkpoints_l2_l3_and_multitp_schema_agreement(self):
        dev = ProbeCheckpointPool(num_slots=8, state_width=4, device="cpu")
        host = ProbeHostCheckpoints(device_ckpts=dev, num_host_slots=8, index_stride=1)
        s = torch.tensor([[1.5, -2.5, 3.0, 0.25]])
        dev.write(slots=torch.tensor([3]), states=s, prefix_lens=torch.tensor([256]), last_token_ids=torch.tensor([42]))
        host.backup_from_device_all_layer_physical(dev, torch.tensor([2]), torch.tensor([3]), "kernel")
        page = host.get_data_page(2, flat=True).clone()
        host2 = ProbeHostCheckpoints(device_ckpts=dev, num_host_slots=8, index_stride=1)
        host2.set_from_flat_data_page(5, page)
        host2.load_to_device_per_layer_physical(dev, torch.tensor([5]), torch.tensor([6]), 0, "kernel")
        torch.testing.assert_close(
            dev.load(slots=torch.tensor([6]), expected_prefix_lens=torch.tensor([256]), expected_last_token_ids=torch.tensor([42])),
            s,
        )

        # Multi-TP schema agreement on pure-attention: rank 0 (dev) and rank 1 (None).
        with mock.patch.object(pool_host_base, "available_host_memory_bytes", return_value=64 << 30):
            def _mk_group():
                return HostPoolGroup([
                    PoolEntry(name=PoolName.KV, host_pool=_DummyKVHostPool(), device_pool=None, layer_mapper=lambda i: i, is_primary_index_anchor=True)
                ])

            spec0, entry0 = build_probe_ckpt_pool_entry(host_group=_mk_group(), checkpoint_pool=dev)
            spec1, entry1 = build_probe_ckpt_pool_entry(host_group=_mk_group(), checkpoint_pool=None)
            self.assertEqual(spec0, spec1)
            self.assertEqual((spec0.indices_from_pool, spec0.hit_policy), (PoolName.KV, PoolHitPolicy.ALL_PAGES))
            self.assertEqual(entry0.host_pool.num_ckpt_slots, entry1.host_pool.num_ckpt_slots)
            self.assertTrue(entry0.host_pool.holds_rows and not entry1.host_pool.holds_rows)
            self.assertEqual(entry1.host_pool.nbytes(), 0)


if __name__ == "__main__":
    unittest.main()
