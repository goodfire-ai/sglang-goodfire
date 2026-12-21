# SPDX-License-Identifier: Apache-2.0
"""Load probe manifests via goodfire-inference, project them at model-placed taps
(activation_tap.py), and attach the ProbeSet that folds the projections."""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

import msgspec
import torch

from sglang.srt.distributed.parallel_state import PP_RANK_LOCAL_KEY_PREFIX
from sglang.srt.layers.probe_types import ProbeIdentity

logger = logging.getLogger(__name__)

# Pipeline-parallel relay keys (rank-local: carried on TP rank 0 only).
PP_PROBE_INTERMEDIATES_KEY = f"{PP_RANK_LOCAL_KEY_PREFIX}probe_intermediates"
PP_PROBE_AGGREGATED_KEY = f"{PP_RANK_LOCAL_KEY_PREFIX}probe_aggregated"
PP_PROBE_EXTEND_ROW_LENS_KEY = f"{PP_RANK_LOCAL_KEY_PREFIX}probe_extend_row_lens"
PP_PROBE_EXTEND_REDUCED_COUNTS_KEY = (
    f"{PP_RANK_LOCAL_KEY_PREFIX}probe_extend_reduced_counts"
)
PP_PROBE_PREFIX_SCORES_KEY = f"{PP_RANK_LOCAL_KEY_PREFIX}probe_prefix_scores"
PP_PROBE_PREFIX_LENS_KEY = f"{PP_RANK_LOCAL_KEY_PREFIX}probe_prefix_lens"
PP_PROBE_PREFIX_REDUCED_COUNTS_KEY = (
    f"{PP_RANK_LOCAL_KEY_PREFIX}probe_prefix_reduced_counts"
)
PP_PROBE_FINAL_STATE_KEY = f"{PP_RANK_LOCAL_KEY_PREFIX}probe_final_state"
PP_PROBE_OPEN_ROWS_KEY = f"{PP_RANK_LOCAL_KEY_PREFIX}probe_open_rows"

_TAP_HOOK_RE = re.compile(r"^(?:\w+\.)*(layers\.\d+(?:(?:\.\w+)*@\w+)?)$")
_STREAM_HOOK_RE = re.compile(
    r"^(?:(?:language_model|model)\.)*model\.materialized_streams\.(\d+)$"
)
_HOOK_PATHS = (
    "a tap the model places, <module>@<port>, such as "
    "model.layers.N.self_attn@input, a layer output model.layers.N, or a Kimi-K3 "
    "attention-residual stream, "
    "model.model.materialized_streams.N"
)


class ProbeInferenceError(ValueError):
    """Rejected probe install (shape, hook path, or runtime incompatibility)."""


class ProbeSite(msgspec.Struct, frozen=True, kw_only=True):
    hook_path: str
    # [max_rows, P_site] fp32; CUDA graphs bind it.
    logits: torch.Tensor
    # Manifest site index (0..K-1) for deterministic column assembly across PP stages.
    site_index: int = 0


class ProbePPPlan(msgspec.Struct, frozen=True, kw_only=True):
    """Per-stage PP relay plan for raw probe tap projections."""

    # Ordered (site_index, width) slices arriving from pp_rank - 1.
    incoming_sites: tuple[tuple[int, int], ...] = ()
    incoming_width: int = 0
    outgoing_width: int = 0
    num_total_sites: int = 0


def build_probe_pp_plan(
    *,
    site_widths: tuple[int, ...],
    stage_owned_sites: list[tuple[int, ...]],
    pp_rank: int,
    pp_size: int,
    hook_paths: tuple[str, ...],
) -> ProbePPPlan:
    """Validate global 1-to-1 tap ownership across PP stages and compute this
    stage's incoming and outgoing relayed column layouts."""
    if len(stage_owned_sites) != pp_size:
        raise ProbeInferenceError(
            f"expected tap ownership from {pp_size} pipeline stages, got "
            f"{len(stage_owned_sites)}"
        )
    num_sites = len(site_widths)
    for site_idx in range(num_sites):
        owners = [
            rank for rank, owned in enumerate(stage_owned_sites) if site_idx in owned
        ]
        if not owners:
            raise ProbeInferenceError(
                f"cannot resolve tap {hook_paths[site_idx]!r} on any pipeline stage"
            )
        if len(owners) > 1:
            raise ProbeInferenceError(
                f"tap {hook_paths[site_idx]!r} resolved on multiple pipeline stages "
                f"{owners}"
            )

    incoming = tuple(
        (site_idx, site_widths[site_idx])
        for rank in range(pp_rank)
        for site_idx in stage_owned_sites[rank]
    )
    incoming_width = sum(width for _, width in incoming)
    local_width = sum(site_widths[site_idx] for site_idx in stage_owned_sites[pp_rank])
    outgoing_width = 0 if pp_rank == pp_size - 1 else incoming_width + local_width
    return ProbePPPlan(
        incoming_sites=incoming,
        incoming_width=incoming_width,
        outgoing_width=outgoing_width,
        num_total_sites=num_sites,
    )


class ProbePack(msgspec.Struct, frozen=True, kw_only=True):
    """One projection block per locally owned site, optional PP relay plan, and
    (on the folding rank) the probe set that folds their columns."""

    sites: tuple[ProbeSite, ...]
    identity: ProbeIdentity
    # [max_rows, P_total] graph-stable concatenation target on the folding rank;
    # empty 0-byte tensor when single-site zero-copy or on non-last PP stages.
    concatenated: torch.Tensor
    probe_set: Any  # goodfire_inference.ProbeSet on the folding rank, None otherwise
    state_width: int = 0
    max_forward_rows: int = 0
    pp_plan: Optional[ProbePPPlan] = None

    def _row_capacity(self) -> int:
        return max(
            self.max_forward_rows,
            int(self.concatenated.shape[0]),
            *(int(site.logits.shape[0]) for site in self.sites[:1]),
        )

    def _check_rows(self, num_tokens: int) -> None:
        capacity = self._row_capacity()
        if capacity > 0 and num_tokens > capacity:
            raise RuntimeError(
                f"probe score buffers hold {capacity} rows but this "
                f"forward has {num_tokens}; lower --chunked-prefill-size or "
                "--max-running-requests"
            )

    def _validate_relayed(
        self, num_tokens: int, relayed: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        expected_width = 0 if self.pp_plan is None else self.pp_plan.incoming_width
        if expected_width == 0:
            if relayed is not None:
                raise RuntimeError(
                    "received unexpected relayed probe intermediates on a stage "
                    "with no upstream probe taps"
                )
            return None
        if relayed is None:
            raise RuntimeError(
                f"expected {expected_width} relayed probe intermediate columns "
                "from upstream PP stages, got None"
            )
        if relayed.ndim != 2 or relayed.shape[1] != expected_width:
            raise RuntimeError(
                f"expected relayed probe intermediates of width {expected_width}, "
                f"got shape {tuple(relayed.shape)}"
            )
        if relayed.shape[0] < num_tokens:
            raise RuntimeError(
                f"relayed probe intermediates have {relayed.shape[0]} rows, "
                f"fewer than this forward's {num_tokens} tokens"
            )
        return relayed[:num_tokens]

    def relay(
        self, num_tokens: int, *, relayed: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        """``[T, S_out]`` contiguous FP32 projections to send to the next PP stage,
        or None if neither this stage nor any earlier stage owns a tap."""
        self._check_rows(num_tokens)
        incoming = self._validate_relayed(num_tokens, relayed)
        if self.pp_plan is not None and self.pp_plan.outgoing_width == 0:
            return None
        if not self.sites:
            return None if incoming is None else incoming.contiguous()
        local_cols = [site.logits[:num_tokens] for site in self.sites]
        if incoming is None and len(local_cols) == 1:
            # Clone off the graph-stable static buffer so async PP isend cannot
            # race with the next microbatch's forward overwriting site.logits.
            return local_cols[0].clone()
        parts = ([incoming] if incoming is not None else []) + local_cols
        return torch.cat(parts, dim=1)

    def assemble(
        self, num_tokens: int, *, relayed: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """``[T, P_total]`` raw scores of this forward's rows in manifest order."""
        self._check_rows(num_tokens)
        incoming = self._validate_relayed(num_tokens, relayed)
        if incoming is None:
            cols = [site.logits[:num_tokens] for site in self.sites]
            if len(cols) == 1:
                return cols[0]
            dest = self.concatenated[:num_tokens]
            torch.cat(cols, dim=1, out=dest)
            return dest

        assert self.pp_plan is not None
        if not self.sites and [
            idx for idx, _ in self.pp_plan.incoming_sites
        ] == list(range(self.pp_plan.num_total_sites)):
            return incoming

        by_index: dict[int, torch.Tensor] = {}
        col_offset = 0
        for site_idx, width in self.pp_plan.incoming_sites:
            by_index[site_idx] = incoming[:, col_offset : col_offset + width]
            col_offset += width
        for site in self.sites:
            by_index[site.site_index] = site.logits[:num_tokens]
        ordered = [by_index[idx] for idx in range(self.pp_plan.num_total_sites)]
        dest = self.concatenated[:num_tokens]
        torch.cat(ordered, dim=1, out=dest)
        return dest


class ProbeManifestMeta(msgspec.Struct, frozen=True, kw_only=True):
    """CPU-only probe manifest metadata for non-IO TP ranks and startup checks."""

    identity: ProbeIdentity
    output_width: int
    state_width: int
    hook_paths: tuple[str, ...] = ()


def canonical_probe_hook_path(hook_path: str) -> str:
    """One spelling per site: ``model.layers.N[...@<port>]`` for a tap,
    ``model.model.materialized_streams.N`` for a Kimi-K3 stream."""
    text = hook_path.strip()
    tap = _TAP_HOOK_RE.fullmatch(text)
    if tap is not None:
        return f"model.{tap.group(1)}"
    stream = _STREAM_HOOK_RE.fullmatch(text)
    if stream is not None:
        return f"model.model.materialized_streams.{stream.group(1)}"
    raise ProbeInferenceError(
        f"a probe hook path must be {_HOOK_PATHS}, got {hook_path!r}"
    )


def _sglang_identity(identity: Any) -> ProbeIdentity:
    return ProbeIdentity(
        checkpoint_hash=identity.checkpoint_hash,
        names=tuple(identity.names),
    )


def load_probe_manifest_metadata(manifest_path: str) -> ProbeManifestMeta:
    """Read CPU-only manifest identity and widths without allocating GPU memory."""
    import goodfire_inference

    try:
        meta = goodfire_inference.probe_manifest_metadata(
            manifest_path,
            canonicalize_hook=canonical_probe_hook_path,
        )
    except ProbeInferenceError:
        raise
    except (TypeError, ValueError) as exc:
        raise ProbeInferenceError(f"{manifest_path}: {exc}") from exc
    return ProbeManifestMeta(
        identity=_sglang_identity(meta.identity),
        output_width=int(meta.output_width),
        state_width=int(meta.state_width),
        hook_paths=tuple(getattr(meta, "hook_paths", ())),
    )


def mark_peer_probe_taps(
    model: torch.nn.Module,
    hook_paths: tuple[str, ...],
    *,
    allow_missing: bool = False,
) -> None:
    """Mark manifest tap sites owned by this stage as peer-active on non-driver
    TP ranks without allocating weights or projection buffers, keeping collective
    boundary paths symmetric."""
    if not hook_paths:
        return
    from sglang.srt.layers.activation_tap import resolve_local_taps, resolve_taps

    try:
        taps = (
            resolve_local_taps(model, list(hook_paths))
            if allow_missing
            else resolve_taps(model, list(hook_paths))
        )
    except AssertionError as error:
        raise ProbeInferenceError(
            f"cannot resolve peer probe taps {list(hook_paths)!r}: {error}"
        ) from error
    for tap in taps.values():
        tap.mark_peer_active()


def compute_probe_max_forward_rows(
    *,
    chunked_prefill_size: Optional[int],
    max_prefill_tokens: Optional[int],
    speculative_num_draft_tokens: Optional[int],
    cuda_graph_config: Any,
    max_running_requests: Optional[int],
    enable_mixed_chunk: bool,
) -> int:
    """Rows the probe score buffers need for the largest forward: a prefill chunk
    (with a mixed chunk's decode rows), a prefill graph bucket, or a full verify."""
    chunked = max(chunked_prefill_size or 0, 0)
    max_prefill = max_prefill_tokens or 0
    spec = max(1, speculative_num_draft_tokens or 1)
    decode = cuda_graph_config.decode
    decode_sizes = list(decode.bs or [])
    if decode.max_bs:
        decode_sizes.append(decode.max_bs)
    decode_bs = max(int(x) for x in decode_sizes) if decode_sizes else 256
    running = max(decode_bs, int(max_running_requests or 0))
    prefill_bs = cuda_graph_config.prefill.bs
    prefill_graph = max(int(x) for x in prefill_bs) if prefill_bs else 0
    prefill = max(chunked, max_prefill)
    if enable_mixed_chunk and chunked:
        # the prefill adder charges the running rows to the chunk budget; the
        # extra headroom does not depend on it (one row per running request).
        prefill += running
    # Ragged TARGET_VERIFY graphs are keyed by token count; an eager verify of
    # more requests than the largest graph batch has spec rows per request.
    verify_tokens = running * spec
    return max(prefill, verify_tokens, prefill_graph, 1)


class ProbeSettings(msgspec.Struct, frozen=True, kw_only=True):
    """What probe installation needs from the resolved configuration."""

    manifest: str
    mmp_config: Optional[str]
    max_forward_rows: int

    @classmethod
    def from_published_config(cls) -> ProbeSettings:
        from sglang.srt.runtime_context import (
            get_exec,
            get_observability,
            get_schedule,
            get_spec,
        )

        observability = get_observability()
        schedule = get_schedule()
        return cls(
            manifest=observability.probe_manifest,
            mmp_config=observability.mmp_config,
            max_forward_rows=compute_probe_max_forward_rows(
                chunked_prefill_size=schedule.chunked_prefill_size,
                max_prefill_tokens=schedule.max_prefill_tokens,
                speculative_num_draft_tokens=get_spec().speculative_num_draft_tokens,
                cuda_graph_config=get_exec().graph.cuda_graph_config,
                max_running_requests=schedule.max_running_requests,
                enable_mixed_chunk=schedule.enable_mixed_chunk,
            ),
        )


def _install_site(
    *,
    model: torch.nn.Module,
    site_spec: Any,
    device: torch.device,
    max_forward_rows: int,
    site_index: int = 0,
    tap: Any = None,
) -> ProbeSite:
    """Project the tensor a model-placed tap exposes, inside the forward."""
    from sglang.srt.layers.activation_tap import resolve_taps

    if tap is None:
        try:
            tap = resolve_taps(model, [site_spec.hook_path])[site_spec.hook_path]
        except AssertionError as error:
            raise ProbeInferenceError(
                f"cannot resolve tap {site_spec.hook_path!r}: {error}"
            ) from error
    if site_spec.weight.shape[1] != tap.hidden_size:
        raise ProbeInferenceError(
            f"{site_spec.hook_path}: probe width {site_spec.weight.shape[1]} != tap width "
            f"{tap.hidden_size}"
        )
    weight = site_spec.weight.to(device=device)
    bias = site_spec.bias.to(device=device)
    width = weight.shape[0]
    site = ProbeSite(
        hook_path=site_spec.hook_path,
        logits=torch.zeros(
            (max_forward_rows, width), dtype=torch.float32, device=device
        ),
        site_index=site_index,
    )
    tap.enable_projection(weight, bias, site.logits)
    logger.info(
        "Installed tap probe: hook=%s site=%s logits=%s device=%s",
        site_spec.hook_path,
        tap.site,
        list(site.logits.shape),
        device,
    )
    return site


def _site_widths(manifest: Any) -> tuple[int, ...]:
    return tuple(int(s.weight.shape[0]) for s in manifest.sites)


def install_probe_inference(
    *,
    model: torch.nn.Module,
    settings: ProbeSettings,
    device: torch.device | str,
    pp_rank: int = 0,
    pp_size: int = 1,
    pp_cpu_group: Any = None,
) -> ProbePack:
    """Load the probe manifest and enable each locally owned site's tap projection.

    Under pipeline parallelism (``pp_size > 1``), non-last stages read CPU-only
    metadata and skip ``load_probe_manifest`` unless they own a local tap; only
    the last stage keeps ``probe_set`` for GPU folding.
    """
    import goodfire_inference
    from sglang.srt.layers.activation_tap import resolve_local_taps

    device_t = torch.device(device)
    is_last_pp_stage = pp_rank == pp_size - 1

    def _load_full_manifest() -> Any:
        try:
            return goodfire_inference.load_probe_manifest(
                settings.manifest,
                device=device_t,
                canonicalize_hook=canonical_probe_hook_path,
            )
        except ProbeInferenceError:
            raise
        except (TypeError, ValueError) as exc:
            raise ProbeInferenceError(f"{settings.manifest}: {exc}") from exc

    manifest: Any = None
    if pp_size == 1 or is_last_pp_stage:
        manifest = _load_full_manifest()
        identity = _sglang_identity(manifest.identity)
        hook_paths = tuple(s.hook_path for s in manifest.sites)
        site_widths: Optional[tuple[int, ...]] = _site_widths(manifest)
        state_width = int(manifest.probe_set.state_width)
    else:
        meta = load_probe_manifest_metadata(settings.manifest)
        identity = meta.identity
        hook_paths = meta.hook_paths
        site_widths = None
        state_width = meta.state_width
        if not hook_paths:
            raise ProbeInferenceError(
                f"{settings.manifest}: manifest metadata has no hook_paths"
            )

    if settings.mmp_config is not None:
        from sglang.srt.entrypoints.openai.mmp import (
            load_mmp_config,
            validate_reported_probes,
        )

        validate_reported_probes(load_mmp_config(settings.mmp_config), identity.names)

    pp_plan: Optional[ProbePPPlan] = None
    local_taps: Optional[dict[str, Any]] = None
    if pp_size == 1:
        assert manifest is not None and site_widths is not None
        local_indices = tuple(range(len(manifest.sites)))
    else:
        try:
            local_taps = resolve_local_taps(model, list(hook_paths))
        except AssertionError as error:
            raise ProbeInferenceError(
                f"cannot resolve local probe taps {list(hook_paths)!r}: {error}"
            ) from error
        local_indices = tuple(
            idx for idx, hook_path in enumerate(hook_paths) if hook_path in local_taps
        )
        if local_indices and manifest is None:
            manifest = _load_full_manifest()
            site_widths = _site_widths(manifest)
        if pp_cpu_group is None:
            raise ProbeInferenceError(
                "pipeline-parallel probe install requires pp_cpu_group"
            )
        gathered: list[Any] = [None] * pp_size
        torch.distributed.all_gather_object(
            gathered, (local_indices, site_widths), group=pp_cpu_group
        )
        stage_owned_sites = [tuple(entry[0]) for entry in gathered]
        if site_widths is None:
            site_widths = next(
                widths for _, widths in reversed(gathered) if widths is not None
            )
        pp_plan = build_probe_pp_plan(
            site_widths=site_widths,
            stage_owned_sites=stage_owned_sites,
            pp_rank=pp_rank,
            pp_size=pp_size,
            hook_paths=hook_paths,
        )

    sites = tuple(
        _install_site(
            model=model,
            site_spec=manifest.sites[idx],
            device=device_t,
            max_forward_rows=settings.max_forward_rows,
            site_index=idx,
            tap=None if local_taps is None else local_taps[hook_paths[idx]],
        )
        for idx in local_indices
    )
    needs_concat = is_last_pp_stage and len(hook_paths) > 1
    concatenated = (
        torch.zeros(
            (settings.max_forward_rows, sum(site_widths)),
            dtype=torch.float32,
            device=device_t,
        )
        if needs_concat
        else torch.empty((0, 0), dtype=torch.float32, device=device_t)
    )
    return ProbePack(
        sites=sites,
        identity=identity,
        concatenated=concatenated,
        probe_set=manifest.probe_set if is_last_pp_stage else None,
        state_width=state_width,
        max_forward_rows=settings.max_forward_rows,
        pp_plan=pp_plan,
    )
