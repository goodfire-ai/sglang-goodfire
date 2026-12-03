# SPDX-License-Identifier: Apache-2.0
"""Probe pack identity."""

from __future__ import annotations

import msgspec


class ProbeIdentity(msgspec.Struct, frozen=True):
    """Live probe pack identity. Frozen so Req tagging cannot drift mid-request."""

    # covers everything that changes a score: the projections, every
    # aggregation, the names and the sites.
    checkpoint_hash: str
    # one per folded output, in output order.
    names: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"probe names must be unique, got {self.names}")

    @property
    def extra_key_fragment(self) -> str:
        return f"probe:{self.checkpoint_hash}"


def empty_named_score_lists(identity: ProbeIdentity) -> dict[str, list[float]]:
    return {name: [] for name in identity.names}


def named_stream_len(payload: dict[str, list[float]]) -> int:
    if not payload:
        return 0
    lengths = {len(v) for v in payload.values()}
    if len(lengths) != 1:
        raise ValueError(f"named probe streams have unequal lengths: {lengths}")
    return next(iter(lengths))
