"""Probe manifest loading, tap installation, CPU metadata, and startup refusals
with goodfire-inference stubbed (CPU CI)."""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()
register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang.srt.arg_groups.probe_hook import check_probe_server_args
from sglang.srt.layers import activation_tap
from sglang.srt.layers.activation_tap import mixer_input_tap
from sglang.srt.layers.probe_inference import (
    PP_PROBE_AGGREGATED_KEY,
    PP_PROBE_FINAL_STATE_KEY,
    PP_PROBE_INTERMEDIATES_KEY,
    PP_PROBE_PREFIX_LENS_KEY,
    PP_PROBE_PREFIX_SCORES_KEY,
    ProbeInferenceError,
    ProbeSettings,
    build_probe_pp_plan,
    canonical_probe_hook_path,
    compute_probe_max_forward_rows,
    install_probe_inference,
    load_probe_manifest_metadata,
    mark_peer_probe_taps,
)
from sglang.srt.models.kimi_k3 import _stream_tap

HIDDEN = 4
TAP = "model.layers.1.self_attn@input"


@pytest.fixture
def _stub_manifest(monkeypatch):
    import goodfire_inference

    specs = {}

    def _load(path, *, device="cpu", canonicalize_hook=None):
        name, hook, rows, scale = specs[path]
        hook = canonicalize_hook(hook) if canonicalize_hook else hook
        names = (name,) if rows == 1 else tuple(f"{name}_{i}" for i in range(rows))
        site = SimpleNamespace(
            hook_path=hook,
            weight=torch.full((rows, HIDDEN), scale),
            bias=torch.zeros(rows),
            names=names,
        )
        identity = SimpleNamespace(checkpoint_hash=f"hash-{name}", names=names)
        return SimpleNamespace(sites=(site,), identity=identity, probe_set=SimpleNamespace(output_width=rows, state_width=rows + 1))

    def _meta(path, *, canonicalize_hook=None):
        m = _load(path, canonicalize_hook=canonicalize_hook)
        return SimpleNamespace(
            identity=m.identity,
            output_width=m.probe_set.output_width,
            state_width=m.probe_set.state_width,
            hook_paths=tuple(s.hook_path for s in m.sites),
        )

    monkeypatch.setitem(goodfire_inference.__dict__, "load_probe_manifest", _load)
    monkeypatch.setitem(goodfire_inference.__dict__, "probe_manifest_metadata", _meta)

    def _register(name: str, hook: str, *, rows: int = 1, scale: float = 1.0) -> str:
        key = f"/stub/{name}_{len(specs)}.toml"
        specs[key] = (name, hook, rows, scale)
        return key

    return _register


@pytest.fixture
def _project_on_cpu(monkeypatch):
    def _project(scores, hidden_states, weight, bias):
        rows = hidden_states.shape[0]
        scores[:rows] = hidden_states.float() @ weight.T + bias

    monkeypatch.setattr(activation_tap, "activation_tap_project_", _project)


def _settings(manifest: str, **overrides) -> ProbeSettings:
    return ProbeSettings(**(dict(manifest=manifest, mmp_config=None, max_forward_rows=8) | overrides))


class _TinyModel(nn.Module):
    def __init__(self, layers=range(3)):
        super().__init__()
        self.taps = nn.ModuleList(
            [mixer_input_tap(prefix=f"model.layers.{i}.self_attn", hidden_size=HIDDEN) for i in layers]
        )


class _KimiK3Streams(nn.Module):
    def __init__(self, num_layers=3):
        super().__init__()
        self.taps = nn.ModuleList([_stream_tap(i, HIDDEN) for i in range(num_layers)])


def _server_args(**overrides):
    return SimpleNamespace(
        **(
            dict(
                mmp_config=None, incremental_streaming_output=False, probe_manifest="/probes/probes.toml",
                speculative_algorithm=None, disaggregation_mode="null", pp_size=1, dcp_size=1, tp_size=1,
                attn_dp_size=1, attn_cp_size=1, ep_join_mode=None, enable_hierarchical_cache=False,
                hicache_storage_backend=None, hicache_host_memory_mode="cache",
                hicache_storage_key_scheme="rank-suffix", enable_unified_cache_external_linker=False,
                enable_hisparse=False, enable_unified_memory=False, enable_two_batch_overlap=False,
                enable_attn_tp_input_scattered=False,
            )
            | overrides
        )
    )


def test_canonical_hook_paths_and_refusals():
    for path in ("model.model.layers.48.self_attn@input", "layers.48.self_attn@input"):
        assert canonical_probe_hook_path(path) == "model.layers.48.self_attn@input"
    for path in ("model.model.materialized_streams.3", "language_model.model.materialized_streams.3"):
        assert canonical_probe_hook_path(path) == "model.model.materialized_streams.3"
    assert canonical_probe_hook_path("model.language_model.layers.3") == "model.layers.3"
    for bad in ("model.layers.3.mlp", "model.norm", "materialized_streams.3", "", "x@y"):
        with pytest.raises(ProbeInferenceError, match="<module>@<port>"):
            canonical_probe_hook_path(bad)


def test_install_projection_and_metadata_parity(_stub_manifest, _project_on_cpu):
    model = _TinyModel()
    manifest = _stub_manifest("example", TAP, scale=0.5)
    pack = install_probe_inference(model=model, settings=_settings(manifest), device="cpu")
    assert pack.identity.names == ("example",)
    model.taps[1].capture(torch.ones(3, HIDDEN))
    assert pack.assemble(3).tolist() == [[2.0], [2.0], [2.0]]
    with pytest.raises(RuntimeError, match="hold 8 rows"):
        pack.assemble(9)

    multi_manifest = _stub_manifest("multi", TAP, rows=2, scale=0.5)
    multi_model = _TinyModel()
    multi_pack = install_probe_inference(model=multi_model, settings=_settings(multi_manifest), device="cpu")
    assert multi_pack.sites[0].logits.shape == (8, 2)
    multi_model.taps[1].capture(torch.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 0.0, 0.0, 0.0]]))
    assert multi_pack.assemble(2).tolist() == [[5.0, 5.0], [1.0, 1.0]]

    # CPU metadata wrapper exposes ProbeIdentity and widths without GPU install.
    meta = load_probe_manifest_metadata(multi_manifest)
    assert (meta.identity, meta.output_width, meta.state_width) == (
        multi_pack.identity, multi_pack.probe_set.output_width, multi_pack.probe_set.state_width
    )


def test_qwen3_5_layer_output_and_kimi_k3_stream_taps(_stub_manifest, _project_on_cpu):
    from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM, layer_output_taps

    body = SimpleNamespace(_first_output_tap=0, layer_output_taps=layer_output_taps("model.language_model.layers", HIDDEN, range(64)))
    qmodel = nn.Module()
    qmodel.taps = body.layer_output_taps
    assert Qwen3_5ForCausalLM._layer_output_capture(body, 39) is None
    pack = install_probe_inference(model=qmodel, settings=_settings(_stub_manifest("l39", "model.layers.39", scale=0.5)), device="cpu")
    Qwen3_5ForCausalLM._layer_output_capture(body, 39)(torch.ones(2, HIDDEN), owned=True)
    assert pack.assemble(2).tolist() == [[2.0], [2.0]]

    # Kimi-K3 stream tap resolution under both prefixes, and missing-site refusal.
    for hook in ("model.model.materialized_streams.2", "language_model.model.materialized_streams.2"):
        kmodel = _KimiK3Streams()
        kpack = install_probe_inference(model=kmodel, settings=_settings(_stub_manifest("s", hook, rows=7, scale=0.5)), device="cpu")
        kmodel.taps[2].capture(torch.ones(3, HIDDEN, dtype=torch.bfloat16))
        assert kpack.assemble(3).tolist() == [[2.0] * 7] * 3
    bad_manifest = _stub_manifest("s", "model.model.materialized_streams.2")
    for model in (_TinyModel(), _KimiK3Streams(num_layers=2)):
        with pytest.raises(ProbeInferenceError, match="cannot resolve tap"):
            install_probe_inference(model=model, settings=_settings(bad_manifest), device="cpu")


def test_install_validates_reported_probes_and_buffer_sizing(tmp_path, _stub_manifest):
    mmp = tmp_path / "mmp.toml"
    mmp.write_text("[mmp]\nversion = 1\n[mmp.probes.other]\nmonitor_id = 'mon'\nversion = 1\n")
    manifest = _stub_manifest("example", TAP)
    with pytest.raises(ValueError, match="unknown probes"):
        install_probe_inference(model=_TinyModel(), settings=_settings(manifest, mmp_config=str(mmp)), device="cpu")

    graphs = SimpleNamespace(decode=SimpleNamespace(bs=[1, 8, 32], max_bs=None), prefill=SimpleNamespace(bs=None))
    rows = dict(
        chunked_prefill_size=4096, max_prefill_tokens=16384, speculative_num_draft_tokens=None,
        cuda_graph_config=graphs, max_running_requests=None, enable_mixed_chunk=False,
    )
    assert compute_probe_max_forward_rows(**rows) == 16384
    rows |= dict(max_prefill_tokens=None, speculative_num_draft_tokens=8)
    assert compute_probe_max_forward_rows(**rows) == 4096
    rows |= dict(max_running_requests=1024)
    assert compute_probe_max_forward_rows(**rows) == 8192
    rows |= dict(enable_mixed_chunk=True, speculative_num_draft_tokens=None)
    assert compute_probe_max_forward_rows(**rows) == 4096 + 1024


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"speculative_algorithm": "EAGLE"}, "--speculative-algorithm EAGLE"),
        ({"dcp_size": 2}, "--dcp-size 2"),
        ({"enable_two_batch_overlap": True}, "--enable-two-batch-overlap"),
        ({"enable_hierarchical_cache": True, "hicache_storage_backend": "mooncake"}, "--hicache-storage-backend mooncake"),
        ({"enable_unified_cache_external_linker": True}, "--enable-unified-cache-external-linker"),
        ({"enable_hisparse": True}, "--enable-hisparse"),
        ({"enable_unified_memory": True}, "--enable-unified-memory"),
    ],
)
def test_startup_guards_reject_unsupported_modes(overrides, message):
    with pytest.raises(ValueError, match=message):
        check_probe_server_args(_server_args(**overrides))


def test_startup_guards_accept_supported_modes_and_check_rust_and_monitors(tmp_path, monkeypatch, _stub_manifest):
    for ok in (
        {"pp_size": 2},
        {"pp_size": 4, "tp_size": 2},
        {"disaggregation_mode": "prefill"},
        {"disaggregation_mode": "decode"},
        {"disaggregation_mode": "decode", "disaggregation_decode_enable_radix_cache": True},
        {"speculative_algorithm": "dflash"},
        {"speculative_algorithm": "DSPARK"},
        {"enable_hierarchical_cache": True, "hicache_storage_backend": "file"},
    ):
        check_probe_server_args(_server_args(**ok))
    mmp = tmp_path / "mmp.toml"
    mmp.write_text(
        '[mmp]\nversion = 1\n[mmp.probes.harm]\nmonitor_id = "mon_harm"\nversion = 3\n'
        '[mmp.monitors.harm]\nreturn_when = "on_request"\nevent_threshold = 0.8\nconfig = {probe = "harm"}\n'
    )
    with pytest.raises(ValueError, match="requires --probe-manifest"):
        check_probe_server_args(_server_args(mmp_config=str(mmp), probe_manifest=None))
    check_probe_server_args(_server_args(mmp_config=str(mmp)))
    check_probe_server_args(_server_args(mmp_config=str(mmp), incremental_streaming_output=True))
    monkeypatch.setenv("SGLANG_RUST_SERVER", "1")
    with pytest.raises(ValueError, match="SGLANG_RUST_SERVER"):
        check_probe_server_args(_server_args())


def _mock_pp_gather(monkeypatch, entries):
    def _gather(out, obj, group=None):
        out[:] = entries

    monkeypatch.setattr(torch.distributed, "all_gather_object", _gather)


def test_pp_multi_stage_reordering_zero_mem_passthrough_and_peer_taps(monkeypatch, _project_on_cpu):
    import goodfire_inference

    # Manifest order mixes stages: site 0 -> layer 5 (stage 2), site 1 -> layer 0 (stage 0), site 2 -> layer 4 (stage 2).
    site_specs = (
        SimpleNamespace(hook_path="model.layers.5.self_attn@input", weight=torch.full((2, HIDDEN), 1.0), bias=torch.tensor([10.0, 20.0]), names=("s0_a", "s0_b")),
        SimpleNamespace(hook_path="model.layers.0.self_attn@input", weight=torch.full((3, HIDDEN), 2.0), bias=torch.tensor([1.0, 2.0, 3.0]), names=("s1_a", "s1_b", "s1_c")),
        SimpleNamespace(hook_path="model.layers.4.self_attn@input", weight=torch.full((1, HIDDEN), 3.0), bias=torch.tensor([100.0]), names=("s2_a",)),
    )
    identity = SimpleNamespace(checkpoint_hash="hash-multi-pp", names=("s0_a", "s0_b", "s1_a", "s1_b", "s1_c", "s2_a"))
    probe_set = SimpleNamespace(output_width=6, state_width=7)
    load_calls = []

    def _load(path, *, device="cpu", canonicalize_hook=None):
        load_calls.append(path)
        return SimpleNamespace(sites=site_specs, identity=identity, probe_set=probe_set)

    monkeypatch.setitem(goodfire_inference.__dict__, "load_probe_manifest", _load)
    monkeypatch.setitem(
        goodfire_inference.__dict__,
        "probe_manifest_metadata",
        lambda path, *, canonicalize_hook=None: SimpleNamespace(
            identity=identity, output_width=6, state_width=7, hook_paths=tuple(s.hook_path for s in site_specs)
        ),
    )
    _mock_pp_gather(monkeypatch, [((1,), (2, 3, 1)), ((), None), ((0, 2), (2, 3, 1))])

    s0, s1, s2 = _TinyModel([0, 1]), _TinyModel([2, 3]), _TinyModel([4, 5])
    p0 = install_probe_inference(model=s0, settings=_settings("/stub/multi.toml"), device="cpu", pp_rank=0, pp_size=3, pp_cpu_group="g")
    load_calls.clear()
    p1 = install_probe_inference(model=s1, settings=_settings("/stub/multi.toml"), device="cpu", pp_rank=1, pp_size=3, pp_cpu_group="g")
    # Pass-through stage owns zero taps and must never call load_probe_manifest.
    assert load_calls == []
    p2 = install_probe_inference(model=s2, settings=_settings("/stub/multi.toml"), device="cpu", pp_rank=2, pp_size=3, pp_cpu_group="g")

    assert p0.probe_set is None and len(p0.sites) == 1 and p0.concatenated.numel() == 0
    assert p1.probe_set is None and len(p1.sites) == 0 and p1.concatenated.numel() == 0
    assert p2.probe_set is probe_set and len(p2.sites) == 2
    assert p0.identity == p1.identity == p2.identity

    x = torch.ones(2, HIDDEN)
    s0.taps[0].capture(x)  # layer 0 -> 2*4 + [1,2,3] = [9, 10, 11]
    msg01 = p0.relay(2)
    # Microbatch isolation: overwriting stage 0's static buffer must not corrupt msg01.
    s0.taps[0].capture(torch.zeros(2, HIDDEN))
    assert msg01.tolist() == [[9.0, 10.0, 11.0]] * 2

    msg12 = p1.relay(2, relayed=msg01)
    assert torch.equal(msg12, msg01)

    s2.taps[0].capture(x)  # layer 4 (site 2) -> [112]
    s2.taps[1].capture(x)  # layer 5 (site 0) -> [14, 24]
    assert p2.assemble(2, relayed=msg12).tolist() == [[14.0, 24.0, 9.0, 10.0, 11.0, 112.0]] * 2

    # Non-driver TP ranks mark only local taps on owning stages.
    peer0, peer1 = _TinyModel([0, 1]), _TinyModel([2, 3])
    hooks = tuple(s.hook_path for s in site_specs)
    mark_peer_probe_taps(peer0, hooks, allow_missing=True)
    mark_peer_probe_taps(peer1, hooks, allow_missing=True)
    assert peer0.taps[0].active and not peer0.taps[1].active
    assert not peer1.taps[0].active and not peer1.taps[1].active


def test_pp_single_site_non_last_stage_and_validation(monkeypatch, _stub_manifest, _project_on_cpu):
    # Single tapped multi-row site on stage 0 must relay cleanly to the folding last stage.
    manifest = _stub_manifest("multi", "model.layers.0.self_attn@input", rows=2, scale=0.5)
    _mock_pp_gather(monkeypatch, [((0,), (2,)), ((), (2,))])
    s0, s1 = _TinyModel([0, 1]), _TinyModel([2, 3])
    p0 = install_probe_inference(model=s0, settings=_settings(manifest), device="cpu", pp_rank=0, pp_size=2, pp_cpu_group="g")
    p1 = install_probe_inference(model=s1, settings=_settings(manifest), device="cpu", pp_rank=1, pp_size=2, pp_cpu_group="g")
    s0.taps[0].capture(torch.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 0.0, 0.0, 0.0]]))
    relayed = p0.relay(2)
    assert relayed.shape == (2, 2)
    assert p1.assemble(2, relayed=relayed).tolist() == [[5.0, 5.0], [1.0, 1.0]]

    # Global tap-ownership validation and rank-local PP relay keys.
    with pytest.raises(ProbeInferenceError, match="on any pipeline stage"):
        build_probe_pp_plan(site_widths=(2, 3), stage_owned_sites=[(0,), ()], pp_rank=0, pp_size=2, hook_paths=("model.layers.0.self_attn@input", "model.layers.99.self_attn@input"))
    with pytest.raises(ProbeInferenceError, match="multiple pipeline stages"):
        build_probe_pp_plan(site_widths=(2,), stage_owned_sites=[(0,), (0,)], pp_rank=0, pp_size=2, hook_paths=("model.layers.0.self_attn@input",))
    plan0 = build_probe_pp_plan(site_widths=(2,), stage_owned_sites=[(), (0,)], pp_rank=0, pp_size=2, hook_paths=("model.layers.1.self_attn@input",))
    assert (plan0.incoming_width, plan0.outgoing_width) == (0, 0)

    from sglang.srt.distributed.parallel_state import _is_rank_local_pp_key

    for key in (PP_PROBE_INTERMEDIATES_KEY, PP_PROBE_AGGREGATED_KEY, PP_PROBE_PREFIX_SCORES_KEY, PP_PROBE_PREFIX_LENS_KEY, PP_PROBE_FINAL_STATE_KEY):
        assert _is_rank_local_pp_key(key)
    assert not _is_rank_local_pp_key("hidden_states") and not _is_rank_local_pp_key("routed_experts")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
