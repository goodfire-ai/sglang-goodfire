"""Named activation taps (``<module path>@<port>``) that models place where a tensor
is complete on every rank; a custom op projects its rows, so graphs record them."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from sglang.srt.utils.custom_op import register_custom_op


@register_custom_op(mutates_args=["scores"])
def activation_tap_project_(
    scores: torch.Tensor,
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> None:
    from goodfire_inference import score_linear_probe

    rows = hidden_states.shape[0]
    scores[:rows].copy_(score_linear_probe(hidden_states, weight, bias))


class TapPoint(nn.Module):
    """One named tap site. Holds no parameters, so weight loading ignores it."""

    def __init__(self, *, site: str, hidden_size: int):
        super().__init__()
        self.site = site
        self.hidden_size = hidden_size
        self._projection: Optional[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = None
        # True on non-IO TP ranks when the IO rank installed a probe at this site,
        # so collective boundary paths (e.g. layer_output_taps) stay symmetric across
        # TP ranks without allocating any weights or projection buffers.
        self._peer_active: bool = False

    @property
    def active(self) -> bool:
        return self._projection is not None or self._peer_active

    def mark_peer_active(self) -> None:
        self._peer_active = True

    def enable_projection(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor,
        scores: torch.Tensor,
    ) -> None:
        assert self._projection is None, (
            f"tap point {self.site} projection enabled twice"
        )
        assert weight.ndim == 2 and weight.shape[1] == self.hidden_size
        assert bias.shape == (weight.shape[0],) and scores.shape[1] == weight.shape[0]
        self._projection = (weight, bias, scores)

    def _project(self, hidden_states: torch.Tensor) -> None:
        if self._projection is not None:
            weight, bias, scores = self._projection
            assert hidden_states.shape[0] <= scores.shape[0], (
                "tap projection row capacity exceeded"
            )
            activation_tap_project_(scores, hidden_states, weight, bias)

    def capture(self, hidden_states: torch.Tensor) -> None:
        self._project(hidden_states)


def mixer_input_tap(*, prefix: str, hidden_size: int) -> TapPoint:
    """Tap on the sequence mixer's input (the input norm's output) at
    ``<prefix>@input``, where ``prefix`` is the mixer's checkpoint path."""
    return TapPoint(site=f"{prefix}@input", hidden_size=hidden_size)


def collect_model_taps(model: nn.Module) -> dict[str, TapPoint]:
    """All TapPoint modules declared on this model (or local pipeline stage)."""
    sites: dict[str, TapPoint] = {}
    for tap in model.modules():
        if not isinstance(tap, TapPoint):
            continue
        assert tap.site not in sites, f"duplicate tap site {tap.site}"
        sites[tap.site] = tap
    return sites


def _find_tap(
    sites: dict[str, TapPoint], hook_path: str, *, require: bool, model_name: str = ""
) -> Optional[TapPoint]:
    site = hook_path if "@" in hook_path else f"{hook_path}@output"
    if site in sites:
        return sites[site]
    module_path, port = site.split("@")
    parts = module_path.split(".")
    if "layers" not in parts:
        assert not require, (
            f"tap resolution needs a hook path under a decoder layer "
            f"(model.layers.<N>[.<module>@<port>]), got {hook_path!r}"
        )
        return None
    layers_at = len(parts) - 1 - parts[::-1].index("layers")
    tail = "." + ".".join(parts[layers_at:]) + "@" + port
    matches = [name for name in sites if name.endswith(tail)]
    if not matches and not require:
        return None
    owner = model_name or "model"
    assert len(matches) == 1, (
        f"tap resolution needs exactly one '@{port}' tap for "
        f"{hook_path!r}, found {matches}; {owner} declares "
        f"{sorted(sites)[:4]}..."
    )
    return sites[matches[0]]


def resolve_local_taps(
    model: nn.Module, hook_paths: list[str]
) -> dict[str, TapPoint]:
    """Resolve only the subset of ``hook_paths`` present on this model shard."""
    sites = collect_model_taps(model)
    resolved: dict[str, TapPoint] = {}
    for path in hook_paths:
        tap = _find_tap(sites, path, require=False, model_name=type(model).__name__)
        if tap is not None:
            resolved[path] = tap
    return resolved


def resolve_taps(model: nn.Module, hook_paths: list[str]) -> dict[str, TapPoint]:
    """The tap behind every hook path (``model.layers.N`` is its ``@output`` tap),
    matched by name or by its ``layers.<N>...@<port>`` tail."""
    sites = collect_model_taps(model)
    owner = type(model).__name__
    resolved: dict[str, TapPoint] = {}
    for path in hook_paths:
        tap = _find_tap(sites, path, require=True, model_name=owner)
        assert tap is not None
        resolved[path] = tap
    return resolved
