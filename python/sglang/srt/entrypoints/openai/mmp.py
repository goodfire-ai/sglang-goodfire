"""The chat-completions binding of the model monitoring protocol (mmp): lazy
import/version check for goodfire_inference.mmp, SGLang request validation,
the async streaming wrapper around ChoiceMonitor, and SSE segment coalescing."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    AsyncIterator,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import msgspec
import numpy as np

if TYPE_CHECKING:
    from goodfire_inference.mmp import MonitorConfig, PlatformProbe

# The mmp version this engine serves (GET /monitors), also without the `probes`
# extra; goodfire_inference.mmp implements the same version.
MMP_VERSION = 1

# Engine-agnostic MMP logic lives in goodfire_inference.mmp (the `probes`
# extra). It loads on first use, so a server without the extra and without
# --mmp-config still serves chat completions.
_MMP_EXPORTS = frozenset(
    {
        "ChoiceMonitor",
        "can_reduce_prompt_max",
        "capabilities_payload",
        "load_mmp_config",
        "needs_prompt_scores",
        "non_stream_monitoring",
        "unscored_tail",
        "validate_reported_probes",
    }
)


def _load_mmp_module() -> Any:
    from goodfire_inference import mmp

    if mmp.MMP_VERSION != MMP_VERSION:
        raise ImportError(
            f"goodfire-inference implements mmp version {mmp.MMP_VERSION}; "
            f"this engine serves version {MMP_VERSION}"
        )
    return mmp


def __getattr__(name: str) -> Any:
    if name in _MMP_EXPORTS:
        return getattr(_load_mmp_module(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def select_monitors(
    deployed: Optional[Tuple[MonitorConfig, ...]],
    request: Any,
) -> Optional[Tuple[MonitorConfig, ...]]:
    """The monitors that run for a chat request, or None when it is not monitored: it
    names no `requested_monitors` (an empty list counts) and no monitor is always-on."""
    if deployed is None:
        if request.requested_monitors is None:
            return None
        raise ValueError(
            "requested_monitors requires a server that deploys monitors "
            "([mmp.monitors] in --mmp-config)"
        )
    selected = _load_mmp_module().select_monitors(deployed, request.requested_monitors)
    if selected is not None and request.return_hidden_states:
        raise ValueError(
            "monitored requests cannot be combined with return_hidden_states: "
            "hidden states stay inside the engine, and the probe scores travel in "
            "delta.monitoring"
        )
    return selected


def _is_abort(meta: Dict[str, Any]) -> bool:
    finish = meta.get("finish_reason")
    return bool(finish) and finish.get("type") == "abort"


def _coalesce_score_chunks(raw: Any) -> Optional[np.ndarray]:
    if isinstance(raw, list):
        if not raw:
            return None
        return raw[0] if len(raw) == 1 else np.concatenate(raw, axis=0)
    return raw


def _take_delta_scores(
    raw_scores: Any,
    cursors: Dict[int, Any],
    index: int,
    *,
    cap: Optional[int] = None,
) -> Optional[np.ndarray]:
    """Slice new rows from list[np.ndarray] or 2D np.ndarray (or None)."""
    if raw_scores is None:
        return None
    if isinstance(raw_scores, list):
        c_idx, r_off, taken = cursors.get(index, (0, 0, 0))
        budget = None if cap is None else cap - taken
        if budget is not None and budget <= 0:
            return None
        parts: List[np.ndarray] = []
        n_chunks = len(raw_scores)
        while c_idx < n_chunks and (budget is None or budget > 0):
            chunk = raw_scores[c_idx]
            size = int(chunk.shape[0])
            avail = size - r_off
            take = avail if budget is None else min(avail, budget)
            if take > 0:
                parts.append(
                    chunk
                    if (r_off == 0 and take == size)
                    else chunk[r_off : r_off + take]
                )
                taken += take
                if budget is not None:
                    budget -= take
            if r_off + take == size:
                c_idx += 1
                r_off = 0
            else:
                r_off += take
        cursors[index] = (c_idx, r_off, taken)
        if not parts:
            return None
        return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
    prev = cursors.get(index, 0)
    avail = (
        int(raw_scores.shape[0])
        if cap is None
        else min(int(raw_scores.shape[0]), cap)
    )
    if avail <= prev:
        return None
    cursors[index] = avail
    return raw_scores[prev:avail]


def evaluate_prompt_monitors(
    monitors: Sequence[MonitorConfig],
    prompt_probe_scores: Any,
    prompt_tokens: int,
    *,
    probe_names: Optional[Sequence[str]] = None,
    prompt_reduced: bool = False,
) -> Tuple[Dict[str, float], List[str]]:
    """Evaluate prompt-reading monitors locally on PD prefill through the public
    goodfire_inference.mmp.ChoiceMonitor API.

    Returns ``(prompt_events, fired)``, where ``fired`` lists the names of
    ``repeat == "once"`` monitors that fired on the prompt.
    """
    prompt_monitors = tuple(m for m in monitors if m.on != "output")
    if not prompt_monitors:
        return {}, []
    ChoiceMonitor = _load_mmp_module().ChoiceMonitor
    role_monitoring, _ = ChoiceMonitor(
        prompt_monitors,
        (),
        prompt_rows=True,
        prompt_scores=False,
        probe_names=probe_names,
        prompt_reduced=prompt_reduced,
    ).step(
        new_tokens=0,
        probe_scores=None,
        prompt_probe_scores=_coalesce_score_chunks(prompt_probe_scores),
        prompt_tokens=prompt_tokens,
        finished=False,
        aborted=False,
    )
    events = dict((role_monitoring or {}).get("events", ()))
    fired = [
        m.name for m in prompt_monitors if m.repeat == "once" and m.name in events
    ]
    return events, fired


def _split_precomputed_prompt(
    monitors: Tuple[MonitorConfig, ...],
    precomputed: Optional[Dict[str, Any]],
) -> Tuple[Tuple[MonitorConfig, ...], Dict[str, float]]:
    """Filter out ``repeat == "once"`` monitors already fired on PD prefill and
    extract the precomputed prompt events dict."""
    if not precomputed:
        return monitors, {}
    prompt_events = dict(precomputed.get("prompt_events") or ())
    fired = set(precomputed.get("fired") or ())
    if not fired:
        return monitors, prompt_events
    decode_monitors = tuple(
        m for m in monitors if not (m.repeat == "once" and m.name in fired)
    )
    return decode_monitors, prompt_events


def _merge_event_dicts(
    base: Mapping[str, float], extra: Mapping[str, float]
) -> Dict[str, float]:
    merged = dict(base)
    for name, value in extra.items():
        merged[name] = max(merged.get(name, value), value)
    return merged


def non_stream_monitoring_for_meta(
    monitors: Tuple[MonitorConfig, ...],
    probes: Tuple[PlatformProbe, ...],
    *,
    prompt_rows: bool,
    prompt_scores: bool,
    meta: Dict[str, Any],
    probe_names: Optional[Sequence[str]] = None,
    prompt_reduced: bool = False,
) -> Dict[str, Any]:
    """Compute non-streaming MMP monitoring, merging any precomputed PD prompt
    events and respecting ``repeat == "once"`` monitors fired on prefill."""
    precomputed = None if prompt_rows else meta.get("probe_prompt_events")
    active_monitors, prefill_prompt_events = _split_precomputed_prompt(
        monitors, precomputed
    )
    monitoring = _load_mmp_module().non_stream_monitoring(
        active_monitors,
        probes,
        prompt_rows=prompt_rows,
        prompt_scores=prompt_scores,
        probe_scores=_coalesce_score_chunks(meta.get("probe_scores")),
        prompt_probe_scores=(
            _coalesce_score_chunks(meta.get("prompt_probe_scores"))
            if prompt_rows
            else None
        ),
        prompt_tokens=meta["prompt_tokens"],
        aborted=_is_abort(meta),
        probe_names=probe_names,
        prompt_reduced=prompt_reduced,
    )
    if prefill_prompt_events:
        monitoring["events"] = _merge_event_dicts(
            prefill_prompt_events, monitoring.get("events", {})
        )
    return monitoring


async def monitor_content_stream(
    source: AsyncIterator[Dict[str, Any]],
    monitors: Tuple[MonitorConfig, ...],
    probes: Tuple[PlatformProbe, ...],
    *,
    prompt_rows: bool,
    prompt_scores: bool,
    probe_names: Optional[Sequence[str]] = None,
    prompt_reduced: bool = False,
) -> AsyncGenerator[Dict[str, Any], None]:
    """Pass each scheduler output on with `monitoring` (and `prompt_monitoring` on
    the first output of each choice), driving goodfire_inference.mmp.ChoiceMonitor
    with delta token counts and delta slices off meta_info['probe_scores'] (capped at
    completion_tokens) and meta_info['prompt_probe_scores']."""
    ChoiceMonitor = _load_mmp_module().ChoiceMonitor

    choice_monitors: Dict[int, Any] = {}
    prev_tokens: Dict[int, int] = {}
    row_cursors: Dict[int, Any] = {}
    prompt_cursors: Dict[int, Any] = {}
    try:
        async for content in source:
            index = content.get("index", 0)
            meta = content["meta_info"]
            finish = meta.get("finish_reason")
            aborted = _is_abort(meta)
            prompt_tokens = meta["prompt_tokens"]
            completion_tokens = meta["completion_tokens"]
            new_tokens = completion_tokens - prev_tokens.get(index, 0)
            prev_tokens[index] = completion_tokens

            delta_scores = _take_delta_scores(
                meta.get("probe_scores"), row_cursors, index, cap=completion_tokens
            )
            prompt_probe_scores = (
                _take_delta_scores(
                    meta.get("prompt_probe_scores"), prompt_cursors, index
                )
                if prompt_rows
                else None
            )

            first = index not in choice_monitors
            prefill_prompt_events: Dict[str, float] = {}
            if first:
                precomputed = None if prompt_rows else meta.get("probe_prompt_events")
                choice_mon_list, prefill_prompt_events = _split_precomputed_prompt(
                    monitors, precomputed
                )
                choice_monitors[index] = ChoiceMonitor(
                    choice_mon_list,
                    probes,
                    prompt_rows=prompt_rows,
                    prompt_scores=prompt_scores,
                    probe_names=probe_names,
                    prompt_reduced=prompt_reduced,
                )
            role_monitoring, segment_monitoring = choice_monitors[index].step(
                new_tokens=new_tokens,
                probe_scores=delta_scores,
                prompt_probe_scores=prompt_probe_scores,
                prompt_tokens=prompt_tokens,
                finished=bool(finish),
                aborted=aborted,
            )
            if first and prefill_prompt_events:
                role_monitoring = dict(role_monitoring or {})
                role_monitoring["events"] = _merge_event_dicts(
                    prefill_prompt_events, role_monitoring.get("events", {})
                )

            # Shallow copy keeps the engine's raw probe rows out of the yielded item
            # and snapshots mutable metadata before the next scheduler output arrives.
            item = {key: value for key, value in content.items() if key != "meta_info"}
            item["meta_info"] = {
                key: value
                for key, value in meta.items()
                if key not in ("probe_scores", "prompt_probe_scores", "probe_prompt_events")
            }
            if role_monitoring is not None:
                item["meta_info"]["prompt_monitoring"] = role_monitoring
            elif first:
                item["meta_info"]["prompt_monitoring"] = {}
            item["meta_info"]["monitoring"] = segment_monitoring
            yield item
    finally:
        await source.aclose()


def coalesce_segment(chunks: List[str], monitoring: Dict[str, Any]) -> str:
    """Fold the sse chunks of one scheduler output into one chunk carrying
    `delta.monitoring`, which the binding requires on every generation chunk."""
    result = msgspec.json.decode(chunks[0].removeprefix("data: "))
    choice = result["choices"][0]
    for raw in chunks[1:]:
        chunk = msgspec.json.decode(raw.removeprefix("data: "))
        other = chunk["choices"][0]
        for key, value in other["delta"].items():
            if value is None:
                continue
            old = choice["delta"].get(key)
            if key in ("content", "reasoning", "reasoning_content"):
                choice["delta"][key] = (old or "") + value
            elif key == "tool_calls":
                # the default wire serializes an absent tool_calls as null
                calls = choice["delta"][key] = old or []
                for call in value:
                    match = next(
                        (c for c in calls if c["index"] == call["index"]), None
                    )
                    if match is None:
                        calls.append(call)
                    else:
                        for field in ("id", "type"):
                            if call.get(field) is not None:
                                match[field] = call[field]
                        function = match.setdefault("function", {})
                        for field, fragment in call.get("function", {}).items():
                            if fragment is not None:
                                function[field] = (function.get(field) or "") + fragment
            elif old is None or old == value:
                choice["delta"][key] = value
            elif isinstance(old, list) and isinstance(value, list):
                # list-valued fragments, such as a wire's internal content parts
                choice["delta"][key] = old + value
            else:
                raise ValueError(f"cannot combine delta field {key!r} across chunks")
        for key, value in other.items():
            if key in ("delta", "index") or value is None:
                continue
            if choice.get(key) is not None and choice[key] != value:
                raise ValueError(f"cannot combine choice field {key!r} across chunks")
            choice[key] = value
        if chunk.get("usage") is not None:
            result["usage"] = chunk["usage"]
    choice["delta"]["monitoring"] = monitoring
    return f"data: {msgspec.json.encode(result).decode()}\n\n"
