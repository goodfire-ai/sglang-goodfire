"""Shared helpers for probe GPU tests: tiny Llama with attention-input tap,
TOML probe manifests, and HTTP client for probe scores."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import msgspec
import requests
import torch

from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

TINY_VOCAB = 128
_TINY_IM_END_TOKEN_ID = 100
TINY_HIDDEN = 256
TINY_LAUNCH_TIMEOUT = 600
HICACHE_SIZE_ARGS = ("--hicache-size", "16")
TINY_SERVER_ARGS = (
    "--dtype", "bfloat16",
    "--attention-backend", "triton",
    "--sampling-backend", "pytorch",
    "--page-size", "16",
    "--chunked-prefill-size", "32",
    "--max-prefill-tokens", "128",
    "--max-total-tokens", "1024",
    "--max-running-requests", "4",
    "--mem-fraction-static", "0.2",
    "--cuda-graph-backend-prefill", "disabled",
    "--enable-cache-report",
    "--stream-interval", "1",
    "--random-seed", "42",
)
TINY_TAP = "model.layers.1.self_attn@input"
COLUMNS = (
    ("max1", {"kind": "meanmax", "window_size": 1}),
    ("meanmax", {"kind": "meanmax", "window_size": 4}),
    ("meanmax8", {"kind": "meanmax", "window_size": 8}),
)
NAMES = tuple(name for name, _ in COLUMNS)
FORCED_TOKEN = 31
_RTOL = 2e-2
_ATOL = 2e-2


def write_tiny_llama(
    directory: Path,
    *,
    seed: int,
    max_position_embeddings: int = 256,
    num_hidden_layers: int = 2,
) -> str:
    """Write a bf16 Llama with word-level tokens t3..t127."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    model_path = directory / "model"
    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=TINY_VOCAB,
        hidden_size=TINY_HIDDEN,
        intermediate_size=512,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=max_position_embeddings,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(model_path)
    words = [f"t{i}" for i in range(3, TINY_VOCAB)]
    words[_TINY_IM_END_TOKEN_ID - 3] = "<|im_end|>"
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2} | {w: i for i, w in enumerate(words, 3)}
    tok = Tokenizer(WordLevel(vocab, unk_token="<pad>"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        additional_special_tokens=["<|im_end|>"],
        chat_template="{% for m in messages %}{{ m['content'] }} <|im_end|> {% endfor %}",
    ).save_pretrained(model_path)
    return str(model_path)


def inference_aggregation(spec: dict) -> dict:
    """Translate a test column spec to goodfire-inference's aggregation dict."""
    kind = spec["kind"]
    if kind != "meanmax":
        raise ValueError(f"unsupported test probe kind {kind!r}")
    agg: dict[str, Any] = {"type": "meanmax", "window": spec["window_size"]}
    if "span_patterns" in spec:
        agg["span_patterns"] = spec["span_patterns"]
    else:
        agg["reset"] = "never"
    return agg


def write_probes(
    path: Path,
    *,
    d_model: int,
    columns: Sequence[tuple[str, dict]],
    hook_path: str,
    seed: int,
) -> None:
    """Write a TOML manifest of single-row probe checkpoints sharing one weight."""
    g = torch.Generator().manual_seed(seed)
    weight = torch.randn(1, d_model, generator=g) / d_model**0.5
    blocks = []
    for name, spec in columns:
        file = f"{path.stem}_{name}.pt"
        torch.save(
            {"weight": weight, "bias": torch.zeros(1), "aggregation": inference_aggregation(spec)},
            path.parent / file,
        )
        site = spec.get("hook_path", hook_path)
        blocks.append(f'[[probes]]\nname = "{name}"\npath = "{file}"\nhook_path = "{site}"\n')
    path.write_text("\n".join(blocks))


_TAP_MODEL_PACKAGE = "probe_tap_models"
_TAP_MODEL_SOURCE = """
from sglang.srt.layers.activation_tap import mixer_input_tap
from sglang.srt.models.llama import LlamaForCausalLM as _LlamaForCausalLM


def _place_taps(model, hidden_size):
    start = getattr(model, "start_layer", 0)
    end = getattr(model, "end_layer", len(model.layers))
    for index in range(start, end):
        layer = model.layers[index]
        tap = mixer_input_tap(prefix=f"model.layers.{index}.self_attn", hidden_size=hidden_size)
        layer.mixer_input_tap = tap
        layer.self_attn.register_forward_pre_hook(
            lambda module, args, kwargs, tap=tap: tap.capture(kwargs["hidden_states"]),
            with_kwargs=True,
        )


class LlamaForCausalLM(_LlamaForCausalLM):
    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        _place_taps(self.model, config.hidden_size)


EntryClass = [LlamaForCausalLM]
"""


def tap_model_env(directory: Path) -> dict[str, str]:
    """Write the external tap-placing model package and return its env vars."""
    pkg = directory / _TAP_MODEL_PACKAGE
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "tap_models.py").write_text(_TAP_MODEL_SOURCE)
    path = os.environ.get("PYTHONPATH")
    return {
        "SGLANG_EXTERNAL_MODEL_PACKAGE": _TAP_MODEL_PACKAGE,
        "PYTHONPATH": str(directory) if not path else f"{directory}{os.pathsep}{path}",
    }


def launch_tiny_probe_server(
    *,
    directory: Path,
    model_path: str,
    probe_path: Path,
    other_args: Sequence[str] = (),
    mmp_path: Optional[Path] = None,
    env: Optional[dict[str, str]] = None,
    base_url: str = DEFAULT_URL_FOR_TEST,
):
    args = [*TINY_SERVER_ARGS, "--probe-manifest", str(probe_path), *other_args]
    if mmp_path is not None:
        args += ["--mmp-config", str(mmp_path)]
    return popen_launch_server(
        model_path,
        base_url,
        timeout=TINY_LAUNCH_TIMEOUT,
        other_args=args,
        env={**(env or {}), **tap_model_env(directory)},
    )


def stop_server(process) -> None:
    if process is not None:
        terminate_and_kill_process_tree(process)


class Chat(msgspec.Struct, kw_only=True):
    """Parsed chat completion response with per-position monitoring scores."""

    content: str
    scores: dict[str, list[Optional[float]]]
    prompt_token_count: Optional[int]
    usage: Optional[dict]
    cached_tokens_details: Optional[dict] = None

    @property
    def cached_tokens(self) -> int:
        details = (self.usage or {}).get("prompt_tokens_details")
        return 0 if not details else details.get("cached_tokens") or 0


def _find_key(value: Any, key: str) -> Any:
    if isinstance(value, dict):
        if value.get(key) is not None:
            return value[key]
        children = value.values()
    elif isinstance(value, list):
        children = value
    else:
        return None
    for child in children:
        found = _find_key(child, key)
        if found is not None:
            return found
    return None


def _place_scores(into: dict[str, list[Optional[float]]], scores: Optional[dict]) -> None:
    for name, block in (scores or {}).items():
        col = into.setdefault(name, [])
        start, values = block["first_position"], block["values"]
        if len(col) < start + len(values):
            col.extend([None] * (start + len(values) - len(col)))
        col[start : start + len(values)] = values


class ProbeServer:
    def __init__(self, base_url: str = DEFAULT_URL_FOR_TEST):
        self.base_url = base_url

    def flush(self, timeout: float = 30) -> None:
        deadline = time.monotonic() + timeout
        while requests.post(self.base_url + "/flush_cache", timeout=30).status_code != 200:
            assert time.monotonic() < deadline, "scheduler did not become idle"
            time.sleep(0.1)

    def generate(
        self, input_ids, sampling_params: dict, *, stream: bool = False, **extra: Any
    ):
        resp = requests.post(
            self.base_url + "/generate",
            json={
                "input_ids": input_ids,
                "sampling_params": sampling_params,
                "return_probe_scores": True,
                "stream": stream,
                **extra,
            },
            timeout=600,
            stream=stream,
        )
        assert resp.status_code == 200, resp.text
        if not stream:
            return resp.json()
        chunks = []
        for line in resp.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            payload = line.removeprefix("data: ")
            if payload == "[DONE]":
                break
            chunks.append(json.loads(payload))
        return chunks

    def chat(self, body: dict, *, stream: bool) -> Chat:
        body = {**body, "stream": stream}
        if stream:
            body.setdefault("stream_options", {"include_usage": True})
        resp = requests.post(
            self.base_url + "/v1/chat/completions", json=body, timeout=600, stream=stream
        )
        assert resp.status_code == 200, resp.text
        if not stream:
            res = resp.json()
            assert "error" not in res and "choices" in res, res
            msg = res["choices"][0]["message"]
            mon = msg.get("monitoring") or {}
            scores: dict[str, list[Optional[float]]] = {}
            _place_scores(scores, mon.get("scores"))
            return Chat(
                content=msg.get("content") or "",
                scores=scores,
                prompt_token_count=mon.get("prompt_token_count"),
                usage=res.get("usage"),
                cached_tokens_details=_find_key(res, "cached_tokens_details"),
            )
        chat = Chat(content="", scores={}, prompt_token_count=None, usage=None)
        done = False
        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue
            payload = line.removeprefix("data: ")
            if payload == "[DONE]":
                done = True
                break
            chunk = json.loads(payload)
            assert "error" not in chunk, chunk
            chat.usage = chunk.get("usage") or chat.usage
            chat.cached_tokens_details = (
                _find_key(chunk, "cached_tokens_details") or chat.cached_tokens_details
            )
            for choice in chunk.get("choices", []):
                delta = choice["delta"]
                chat.content += delta.get("content") or ""
                mon = delta.get("monitoring")
                if mon is not None:
                    _place_scores(chat.scores, mon.get("scores"))
                    if "prompt_token_count" in mon:
                        chat.prompt_token_count = mon["prompt_token_count"]
        assert done, "stream ended without [DONE]"
        return chat


class Generation(msgspec.Struct, frozen=True, kw_only=True):
    """One ``/generate`` output with its probe rows."""

    input_ids: list[int]
    output_ids: list[int]
    text: str
    prompt_scores: dict[str, list[float]]
    output_scores: dict[str, list[float]]
    cached_tokens: int
    cached_tokens_details: Optional[dict]
    num_retractions: int
    correct_drafts_histogram: Optional[list[int]]

    @classmethod
    def from_output(cls, input_ids: list[int], output: dict) -> Generation:
        meta = output["meta_info"]
        return cls(
            input_ids=list(input_ids),
            output_ids=output["output_ids"],
            text=output["text"],
            prompt_scores=meta["prompt_probe_scores"],
            output_scores=meta["probe_scores"],
            cached_tokens=meta["cached_tokens"],
            cached_tokens_details=meta.get("cached_tokens_details"),
            num_retractions=meta["num_retractions"],
            correct_drafts_histogram=meta.get("spec_correct_drafts_histogram"),
        )

    @property
    def rows(self) -> int:
        return len(next(iter(self.output_scores.values())))


def write_model_and_probe(directory: Path) -> tuple[str, Path]:
    model_path = write_tiny_llama(directory, seed=42)
    probe_path = directory / "probes.toml"
    write_probes(probe_path, d_model=TINY_HIDDEN, columns=COLUMNS, hook_path=TINY_TAP, seed=42)
    return model_path, probe_path


def params(new_tokens: int) -> dict:
    return {
        "temperature": 0,
        "max_new_tokens": new_tokens,
        "ignore_eos": True,
        "logit_bias": {str(FORCED_TOKEN): 100},
    }


def result_of(case, prompt: list[int], new_tokens: int, output: dict) -> Generation:
    meta = output["meta_info"]
    case.assertEqual(output["output_ids"], [FORCED_TOKEN] * new_tokens)
    case.assertEqual(set(meta["prompt_probe_scores"]), set(NAMES))
    for name in NAMES:
        case.assertEqual(len(meta["prompt_probe_scores"][name]), len(prompt))
        case.assertEqual(len(meta["probe_scores"][name]), new_tokens - 1)
    return Generation.from_output(prompt, output)


def generate(case, server: ProbeServer, prompt: list[int], new_tokens: int) -> Generation:
    return result_of(case, prompt, new_tokens, server.generate(prompt, params(new_tokens)))


def assert_scores_close(actual: Generation, expected: Generation) -> None:
    assert actual.output_ids == expected.output_ids
    for name in NAMES:
        assert_rows_close(actual.prompt_scores[name], expected.prompt_scores[name], f"prompt {name}")
        assert_rows_close(actual.output_scores[name], expected.output_scores[name], f"output {name}")


def assert_matches_cold(case, server: ProbeServer, prompt, cached: Generation) -> None:
    server.flush()
    cold = generate(case, server, prompt, len(cached.output_ids))
    case.assertEqual(cold.cached_tokens, 0)
    assert_scores_close(cached, cold)


def assert_rows_close(got, want, msg: str, *, atol: float = _ATOL, rtol: float = _RTOL) -> None:
    """Compare score rows NaN-aware (None mapped to NaN)."""

    def _tensor(vals):
        return torch.tensor([math.nan if v is None else v for v in vals], dtype=torch.float64)

    torch.testing.assert_close(
        _tensor(got), _tensor(want), rtol=rtol, atol=atol, equal_nan=True, msg=lambda m: f"{msg}: {m}"
    )


def prompt_tokens(length: int, *, seed: int = 0) -> list[int]:
    """Tokens in [3, 98)."""
    return [3 + (17 * i + 7 + 13 * seed) % 95 for i in range(length)]
