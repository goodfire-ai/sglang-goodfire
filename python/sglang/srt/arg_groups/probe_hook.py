"""Startup checks for probe monitoring (--probe-manifest and --mmp-config)."""

from __future__ import annotations

import logging
from typing import Any

from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Logged once at startup when probes are loaded.
UNGUARDED_ENGINE_WARNING = (
    "Probe monitors are loaded, but this server applies no monitor rules and "
    "blocks nothing. Serve it behind a gateway that uses goodfire-monitor with "
    "monitor rules, and keep this engine port private."
)

# Speculative workers that fold the committed rows of each chain verify.
PROBE_SPECULATIVE_ALGORITHMS = ("DSPARK", "DFLASH")


def check_probe_server_args(server_args: Any) -> None:
    cfg = resolved_view(server_args)
    _check_monitor_config(cfg)
    if not cfg.probe_manifest:
        return
    unsupported = unsupported_probe_runtimes(cfg)
    if unsupported:
        raise ValueError(
            "--probe-manifest is not supported with "
            + "; ".join(unsupported)
            + ". Launch without them."
        )
    logger.warning(UNGUARDED_ENGINE_WARNING)


def _check_monitor_config(cfg: Any) -> None:
    if cfg.mmp_config is None:
        return
    from sglang.srt.entrypoints.openai.mmp import load_mmp_config

    # monitors are optional; a config without them needs no probes.
    if load_mmp_config(cfg.mmp_config).monitors is None:
        return
    if not cfg.probe_manifest:
        raise ValueError("[mmp.monitors] in --mmp-config requires --probe-manifest")


def unsupported_probe_runtimes(cfg: Any) -> list[str]:
    """Runtimes the probe fold cannot follow, each with its reason: a reused prefix
    resumes from its saved fold checkpoint and gathers stored scalar output scores
    at its KV slots, so nothing may move KV past the fold."""
    from sglang.srt.mem_cache.pool_host.probe import PROBE_ROW_STORAGE_BACKENDS

    return [
        reason
        for unsupported, reason in (
            (
                envs.SGLANG_RUST_SERVER.get(),
                "SGLANG_RUST_SERVER: the Rust server does not carry probe scores "
                "or run MMP monitors",
            ),
            (
                cfg.speculative_algorithm is not None
                and cfg.speculative_algorithm.upper()
                not in PROBE_SPECULATIVE_ALGORITHMS,
                f"--speculative-algorithm {cfg.speculative_algorithm}: only "
                f"{' and '.join(PROBE_SPECULATIVE_ALGORITHMS)} fold the committed "
                "rows of their verify",
            ),
            (
                cfg.dcp_size > 1,
                f"--dcp-size {cfg.dcp_size}: KV slots are virtual locations across "
                "the decode context parallel ranks, beyond the per-rank score store",
            ),
            (
                cfg.enable_hierarchical_cache
                and cfg.hicache_storage_backend is not None
                and cfg.hicache_storage_backend not in PROBE_ROW_STORAGE_BACKENDS,
                f"--hicache-storage-backend {cfg.hicache_storage_backend}: it does "
                "not carry the probe scores of its KV pages (supported: "
                f"{', '.join(PROBE_ROW_STORAGE_BACKENDS)})",
            ),
            (
                cfg.enable_hierarchical_cache
                and cfg.hicache_host_memory_mode == "buffer_only",
                "--hicache-host-memory-mode buffer_only: its staging path does "
                "not carry the probe scores of its KV",
            ),
            (
                cfg.enable_hierarchical_cache
                and cfg.hicache_storage_key_scheme == "unified",
                "--hicache-storage-key-scheme unified: its storage keys carry no "
                "sidecar pools such as the probe scores",
            ),
            (
                cfg.enable_unified_cache_external_linker,
                "--enable-unified-cache-external-linker: externally linked KV "
                "pages do not carry probe scores or checkpoints",
            ),
            (
                cfg.enable_hisparse,
                "--enable-hisparse: sparse attention KV management does not "
                "carry probe scores or checkpoints",
            ),
            (
                cfg.enable_unified_memory,
                "--enable-unified-memory: its compaction relocates KV between "
                "slots, which the per-slot probe scores do not follow",
            ),
            (
                cfg.enable_two_batch_overlap,
                "--enable-two-batch-overlap: the second micro-batch overwrites "
                "the probe rows the first one wrote",
            ),
        )
        if unsupported
    ]
