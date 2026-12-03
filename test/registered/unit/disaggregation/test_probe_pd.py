"""Unit tests for probe monitoring under Prefill/Decode (PD) disaggregation:
MetadataBuffers slots/overflow, bootstrap hash validation, RetractionBackup
save/restore, Decode handoff validation, PP4 prefill handoff, and MMP parity."""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()
register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import asyncio
import dataclasses
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import torch
from goodfire_inference.mmp import MonitorConfig, PlatformProbe

from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer, CommonKVManager, PrefillServerInfo,
)
from sglang.srt.disaggregation.decode import DecodeRequest, DecodeTransferQueue
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.utils import (
    PROBE_META_FLAG_VALID, MetadataBuffers, ProbeMetadataError,
)
from sglang.srt.entrypoints.openai.mmp import (
    evaluate_prompt_monitors, monitor_content_stream, non_stream_monitoring_for_meta,
)
from sglang.srt.layers.probe_inference import PP_PROBE_AGGREGATED_KEY, PP_PROBE_FINAL_STATE_KEY
from sglang.srt.layers.probe_types import ProbeIdentity
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import IndexedReqList, ListKind
from sglang.srt.managers.scheduler_pp_mixin import PPBatchMetadata
from sglang.srt.mem_cache.common import (
    RetractionBackup, backup_kv_cache, restore_kv_cache, start_restore_kv_cache,
)
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.runtime_context import (
    get_parallel, is_probe_fold_rank, is_probe_stage_driver, is_scheduler_io_rank,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


def _make_buf(size=4, *, probe_state_width=0, kv_checksum_enabled=False):
    return MetadataBuffers(
        size=size, hidden_size=16, hidden_states_dtype=torch.float32,
        max_sampling_mask_tokens=64, kv_checksum_enabled=kv_checksum_enabled,
        probe_state_width=probe_state_width,
    )


def test_metadata_buffers_probe_slots_roundtrip_and_overflow():
    base = _make_buf(probe_state_width=0, kv_checksum_enabled=True)
    buf = _make_buf(probe_state_width=20, kv_checksum_enabled=True)
    ptrs, _, items = buf.get_buf_infos()
    assert len(ptrs) == len(base.get_buf_infos()[0]) + 3
    assert ptrs[-1] == buf.kv_checksum.data_ptr() and items[-1] == 64
    assert ptrs[-4:-1] == [buf.probe_state.data_ptr(), buf.probe_meta.data_ptr(), buf.probe_prompt_events.data_ptr()]
    assert buf.probe_state.shape == (4, 20) and buf.probe_meta.shape == (4, 4)
    assert buf.probe_prompt_events.shape == (4, MetadataBuffers.PROBE_PROMPT_EVENTS_MAX_BYTES)

    state = torch.arange(20, dtype=torch.float32) * 0.25
    buf.set_probe_data(2, state=state, prefix_len=128, last_token_id=991, prompt_events={"harm": 2.5}, fired=["harm"])
    got, plen, tok, payload, flags = buf.get_probe_data(2)
    assert torch.equal(got, state) and (plen, tok, flags) == (128, 991, PROBE_META_FLAG_VALID)
    assert payload == {"prompt_events": {"harm": 2.5}, "fired": ["harm"]}

    buf.set_probe_data(1, state=state, prefix_len=16, last_token_id=7)
    assert buf.get_probe_data(1)[1:] == (16, 7, None, PROBE_META_FLAG_VALID)
    buf.clear_slot(2)
    assert buf.get_probe_data(2)[1:] == (0, 0, None, 0)

    huge = {f"monitor_{i:04d}": float(i) for i in range(400)}
    with pytest.raises(ProbeMetadataError, match="exceeds disaggregation metadata capacity"):
        buf.set_probe_data(3, state=state, prefix_len=32, last_token_id=5, prompt_events=huge)
    assert int(buf.probe_meta[3, 3].item()) == 0


def test_bootstrap_probe_pack_hash_validation():
    row = dict(attn_tp_size=1, attn_tp_rank=0, attn_cp_size=1, attn_cp_rank=0, attn_dp_size=1,
               attn_dp_rank=0, pp_size=2, pp_rank=0, system_dp_size=1, system_dp_rank=0,
               rank_ip="127.0.0.1", rank_port=9000, page_size=16, kv_cache_dtype="bf16")
    with patch.object(CommonKVBootstrapServer, "run"):
        server = CommonKVBootstrapServer("127.0.0.1", 0)
    assert asyncio.run(server._handle_route_put(SimpleNamespace(json=AsyncMock(return_value={**row, "probe_pack_hash": "hash-a"})))).status == 200
    assert asyncio.run(server._handle_route_put(SimpleNamespace(json=AsyncMock(return_value={**row, "pp_rank": 1, "probe_pack_hash": "hash-b"})))).status == 400

    for prefill_h, decode_h, should_ok in (("", "", True), ("hash-a", "hash-a", True), ("hash-a", "hash-b", False), ("hash-a", "", False), ("", "hash-a", False)):
        mgr = CommonKVManager.__new__(CommonKVManager)
        mgr.prefill_info_table, mgr.probe_pack_hash = {}, decode_h
        mgr.kv_args = SimpleNamespace(page_size=16, engine_rank=0)
        mgr.kv_cache_dtype_str, mgr.kv_layout, mgr.dsv41_spec_layout, mgr.spec_kv_layout = "bf16", None, None, None
        mgr.attn_tp_size = mgr.attn_cp_size = mgr.pp_size = mgr.dcp_size = 1
        mgr.attn_cp_rank = mgr.pp_rank = 0
        mgr.is_mla_backend = mgr.is_hybrid_mla_backend = False
        payload = dataclasses.asdict(PrefillServerInfo(
            attn_tp_size=1, attn_cp_size=1, dp_size=1, pp_size=1, page_size=16,
            kv_cache_dtype="bf16", follow_bootstrap_room=True, probe_pack_hash=prefill_h,
        ))
        if not prefill_h:
            payload.pop("probe_pack_hash")
        resp = MagicMock(status_code=200)
        resp.json.return_value = payload
        with patch("sglang.srt.disaggregation.common.conn.requests.get", return_value=resp):
            if should_ok:
                assert mgr.try_ensure_parallel_info("127.0.0.1:9000") is True
            else:
                with pytest.raises(RuntimeError, match="Probe pack hash mismatch"):
                    mgr.try_ensure_parallel_info("127.0.0.1:9000")


class _StubProbeManager:
    def __init__(self, pool_size: int = 8, state_width: int = 6):
        self._state = torch.zeros((pool_size, state_width), dtype=torch.float32)
        self._slot_lengths = torch.full((pool_size,), -1, dtype=torch.int64)
        self._initial_state = torch.full((1, state_width), -9.0, dtype=torch.float32)

    def snapshot_slot_cpu(self, idx: int):
        return self._state[idx].cpu().clone(), int(self._slot_lengths[idx].item())

    def restore_slot(self, idx: int, state: torch.Tensor, prefix_len: int):
        self._state[idx].copy_(state)
        self._slot_lengths[idx] = int(prefix_len)

    def reset_slot_to_initial(self, idx: int, prefix_len: int):
        self.restore_slot(idx, self._initial_state[0], prefix_len)


def test_retraction_backup_preserves_probe_state_cpu_and_host_pool():
    mgr, saved, alloc = _StubProbeManager(), torch.tensor([1.0, -2.5, 3.25, 0.5, 4.0, -1.0]), SimpleNamespace(state=None)
    mgr.restore_slot(2, saved, 42)
    req = SimpleNamespace(seqlen=43, kv=SimpleNamespace(req_pool_idx=2, retraction_backup=None))
    req.offload_kv_cache = lambda _p, _a: setattr(req.kv, "retraction_backup", RetractionBackup(cpu_tensors=("kv",)))
    req.load_kv_cache = lambda _p, _a: setattr(req.kv, "retraction_backup", None)
    with patch("sglang.srt.mem_cache.common.retraction_needs_rebootstrap", return_value=False):
        assert backup_kv_cache(req, None, None, alloc, "cpu_tensor", probe_aggregation_manager=mgr)
    mgr._state[2].zero_(); mgr._slot_lengths[2] = -1; req.kv.req_pool_idx = 5
    restore_kv_cache(req, None, None, alloc, "cpu_tensor", probe_aggregation_manager=mgr)
    assert torch.equal(mgr._state[5], saved) and int(mgr._slot_lengths[5].item()) == 42

    req2 = SimpleNamespace(seqlen=43, kv=SimpleNamespace(req_pool_idx=5, retraction_backup=None))
    tree = SimpleNamespace(
        backup_kv_cache=lambda r: RetractionBackup(host_indices=torch.tensor([0])),
        start_restore_kv_cache=lambda r, b, copy_stream=None: None,
    )
    with patch("sglang.srt.mem_cache.common.retraction_needs_rebootstrap", return_value=False):
        assert backup_kv_cache(req2, tree, None, alloc, "host_pool", probe_aggregation_manager=mgr)
    req2.kv.req_pool_idx = 6
    start_restore_kv_cache(req2, tree, probe_aggregation_manager=mgr)
    assert torch.equal(mgr._state[6], saved) and int(mgr._slot_lengths[6].item()) == 42


def test_decode_commit_probe_handoff_validates_and_restores():
    bufs, mgr = _make_buf(probe_state_width=6), _StubProbeManager(state_width=6)
    queue = DecodeTransferQueue.__new__(DecodeTransferQueue)
    queue.metadata_buffers = bufs
    queue.scheduler = SimpleNamespace(tp_worker=SimpleNamespace(model_runner=SimpleNamespace(probe_aggregation_manager=mgr)))
    state = torch.tensor([0.5, 1.5, -0.5, 2.0, -3.0, 4.0])
    bufs.set_probe_data(1, state=state, prefix_len=4, last_token_id=77, prompt_events={"p_mon": 3.0}, fired=["p_mon"])

    def _dreq(*, host_staged=False, tokens=(10, 20, 30, 77)):
        bkp = RetractionBackup(host_indices=torch.tensor([0])) if host_staged else None
        req = SimpleNamespace(
            rid="r1", bootstrap_host="10.0.0.1", origin_input_ids=list(tokens), output_ids=[],
            kv=SimpleNamespace(req_pool_idx=3, retraction_backup=bkp), probe_prompt_events=None, to_finish=None,
        )
        return DecodeRequest(req=req, kv_receiver=MagicMock(), metadata_buffer_index=1, host_staged=host_staged)

    dreq = _dreq()
    assert queue._commit_probe_handoff(dreq, 1) is True
    assert torch.equal(mgr._state[3], state) and int(mgr._slot_lengths[3].item()) == 4
    assert dreq.req.probe_prompt_events == {"prompt_events": {"p_mon": 3.0}, "fired": ["p_mon"]}

    hs = _dreq(host_staged=True)
    assert queue._commit_probe_handoff(hs, 1) is True
    assert torch.equal(hs.req.kv.retraction_backup.probe_state_cpu[0], state) and hs.req.kv.retraction_backup.probe_state_cpu[1] == 4

    bad = _dreq(tokens=(10, 20, 30, 999))
    with patch("sglang.srt.disaggregation.decode.prepare_abort") as mock_abort:
        assert queue._commit_probe_handoff(bad, 1) is False
    mock_abort.assert_called_once()
    assert bad.kv_receiver is None


def test_pp4_prefill_middle_and_last_stage_probe_handoff():
    """PP4 stages (middle pp_rank=1,2 and fold pp_rank=3) populate MetadataBuffers cleanly."""
    identity = ProbeIdentity(checkpoint_hash="h", names=("harm",))
    monitors = {
        "p_only": MonitorConfig("p_only", "on_request", 1.0, probe="harm", on="prompt"),
        "both_once": MonitorConfig("both_once", "on_request", 1.0, probe="harm", on="both", repeat="once"),
    }
    state_row = torch.tensor([1.5, -0.5, 2.0, 0.25, -1.0, 3.0])
    pp_outputs = PPProxyTensors({
        "next_token_ids": torch.tensor([5]),
        PP_PROBE_AGGREGATED_KEY: torch.tensor([[-1.0], [2.5], [0.2]], dtype=torch.float32),
        PP_PROBE_FINAL_STATE_KEY: state_row.unsqueeze(0).clone(),
    })
    with patch(
        "sglang.srt.disaggregation.prefill.get_disagg",
        return_value=SimpleNamespace(disaggregation_decode_allocation_policy=""),
    ):
        for pp_rank in range(4):
            with get_parallel().override(pp_size=4, pp_rank=pp_rank, attn_tp_size=1, attn_tp_rank=0, attn_cp_rank=0):
                if pp_rank in (1, 2):
                    assert is_probe_stage_driver() and not is_probe_fold_rank() and not is_scheduler_io_rank()
                mgr = _StubProbeManager(pool_size=4, state_width=6) if pp_rank == 3 else None
                if mgr is not None:
                    mgr.restore_slot(1, state_row, 3)
                sched = object.__new__(Scheduler)
                sched.__dict__.update(
                    disaggregation_mode=DisaggregationMode.PREFILL, _pp_spec_relay=False,
                    probe_identity=identity, mmp_monitors_by_name=monitors,
                    disagg_metadata_buffers=_make_buf(size=2, probe_state_width=6),
                    pp_group=SimpleNamespace(rank_in_group=pp_rank, world_size=4, is_first_rank=(pp_rank == 0), is_last_rank=(pp_rank == 3)),
                    tp_worker=SimpleNamespace(model_runner=SimpleNamespace(probe_aggregation_manager=mgr, sampling_observer=None)),
                    future_map=SimpleNamespace(stash=lambda *a, **k: None), spec_algorithm=SpeculativeAlgorithm.NONE,
                    batch_result_processor=MagicMock(snapshot_auxiliary_output_starts=lambda *a, **k: None),
                    disagg_prefill_transfer_queue=IndexedReqList(ListKind.PD_SENDING), metrics_reporter=MagicMock(),
                    checkpoint_disagg_prefill=lambda r: None, maybe_send_health_check_signal=lambda: None,
                    send_kv_chunk=lambda r, **k: sched._set_probe_metadata_buf(r),
                )
                req = SimpleNamespace(
                    rid=f"r-{pp_rank}", origin_input_ids=[10, 20, 77], output_ids=[], owner_list=None,
                    return_probe_scores=True, return_prompt_probe_scores=True, reduce_prompt_probe_scores=False,
                    return_logprob=False, return_sampling_mask=False, pending_bootstrap=False,
                    discard_output_reason=None, to_finish=None, finished_reason=None, grammar=None,
                    mmp_monitor_names=("p_only", "both_once"), probe_identity=identity,
                    prompt_probe_scores=[], prompt_probe_scores_len=0, probe_scores=[], probe_scores_len=0,
                    _probe_handoff=None, metadata_buffer_index=0, kv=SimpleNamespace(req_pool_idx=1), time_stats=MagicMock(),
                )
                batch = SimpleNamespace(
                    reqs=[req], chunked_req=None, return_logprob=False, spec_algorithm=SpeculativeAlgorithm.NONE,
                    spec_info=None, req_pool_indices=torch.tensor([1]), prefill_stats=None, dp_cooperation_info=None,
                )
                res = sched._pp_prep_batch_result(batch, PPBatchMetadata(can_run_cuda_graph=False, extend_input_len_per_req=[3], extend_start_per_req=[0]), pp_outputs)
                sched.process_batch_result_disagg_prefill(batch, res)
                got, plen, tok, payload, flags = sched.disagg_metadata_buffers.get_probe_data(0)
                assert torch.equal(got, state_row) and (plen, tok, flags) == (3, 77, PROBE_META_FLAG_VALID)
                assert payload == {"prompt_events": {"p_only": 2.5, "both_once": 2.5}, "fired": ["both_once"]}
    assert PP_PROBE_AGGREGATED_KEY not in pp_outputs.tensors and PP_PROBE_FINAL_STATE_KEY not in pp_outputs.tensors


def test_decode_mmp_prompt_events_and_repeat_once_parity_with_unified():
    monitors = (
        MonitorConfig("p_only", "on_request", 1.0, probe="harm", on="prompt"),
        MonitorConfig("both_once_hit", "on_request", 1.0, probe="harm", on="both", repeat="once"),
        MonitorConfig("both_once_miss", "on_request", 5.0, probe="harm", on="both", repeat="once"),
        MonitorConfig("both_always", "on_request", 1.0, probe="harm", on="both", repeat="always"),
        MonitorConfig("out_end", "on_request", 2.0, probe="harm", on="output", read="end"),
    )
    arr = lambda *vals: np.array(vals, dtype=np.float32).reshape(-1, 1)
    probes, prompt_scores = (PlatformProbe("harm", "mon_harm", 1),), arr(-1.0, 2.5, 0.2)
    prompt_events, fired = evaluate_prompt_monitors(monitors, prompt_scores, prompt_tokens=3, probe_names=("harm",))
    assert prompt_events == {"p_only": 2.5, "both_once_hit": 2.5, "both_always": 2.5} and fired == ["both_once_hit"]
    precomputed = {"prompt_events": prompt_events, "fired": fired}

    def _items(extra):
        return [
            {"index": 0, "meta_info": {"prompt_tokens": 3, "completion_tokens": ct, "finish_reason": fr, "probe_scores": arr(*out), **extra}}
            for ct, fr, out in ((1, None, ()), (3, None, (1.5, 6.0)), (4, {"type": "stop"}, (1.5, 6.0, 3.0)))
        ]

    async def _run(items, *, prompt_rows: bool):
        async def _src():
            for it in items:
                yield it
        return [x async for x in monitor_content_stream(_src(), monitors, probes, prompt_rows=prompt_rows, prompt_scores=False, probe_names=("harm",))]

    u_items, d_items = _items({"prompt_probe_scores": prompt_scores}), _items({"probe_prompt_events": precomputed})
    u_out, d_out = asyncio.run(_run(u_items, prompt_rows=True)), asyncio.run(_run(d_items, prompt_rows=False))
    for u, d in zip(u_out, d_out, strict=True):
        assert d["meta_info"] == u["meta_info"] and "probe_prompt_events" not in d["meta_info"]
    assert "both_once_hit" not in d_out[1]["meta_info"]["monitoring"].get("events", {})
    assert "both_once_hit" not in d_out[2]["meta_info"]["monitoring"].get("events", {})
    assert d_out[1]["meta_info"]["monitoring"]["events"]["both_once_miss"] == 6.0
    assert "both_once_miss" not in d_out[2]["meta_info"]["monitoring"].get("events", {})
    assert d_out[2]["meta_info"]["monitoring"]["events"]["out_end"] == 3.0
    assert non_stream_monitoring_for_meta(monitors, probes, prompt_rows=False, prompt_scores=False, meta=d_items[-1]["meta_info"], probe_names=("harm",)) == (
        non_stream_monitoring_for_meta(monitors, probes, prompt_rows=True, prompt_scores=False, meta=u_items[-1]["meta_info"], probe_names=("harm",))
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
