"""With probes loaded, the chat path renders the control strings a caller types as
text: in messages and in the continue_final_message prefix.

Needs real tokenizers: set PROBE_CONTROL_TOKEN_MODELS to ``name=path`` pairs,
comma-separated (for example ``kimi_k3=/models/kimi-k3.1,qwen3_5=/models/qwen3.5``).
"""

from __future__ import annotations

import os
from collections import Counter, OrderedDict
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.parser.python_chat_template import (
    install_python_chat_template,
    resolve_python_chat_template,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

_MODELS = dict(
    pair.split("=", 1)
    for pair in os.environ.get("PROBE_CONTROL_TOKEN_MODELS", "").split(",")
    if "=" in pair
)
needs_models = pytest.mark.skipif(not _MODELS, reason="PROBE_CONTROL_TOKEN_MODELS not set")


def test_startup_warns_only_with_probes():
    from sglang.srt.arg_groups import probe_hook

    cfg = SimpleNamespace(mmp_config=None, probe_manifest=None)
    with patch.object(probe_hook, "resolved_view", lambda args: args), patch.object(
        probe_hook, "unsupported_probe_runtimes", lambda c: []
    ), patch.object(probe_hook.logger, "warning") as warning:
        probe_hook.check_probe_server_args(cfg)
        warning.assert_not_called()
        cfg.probe_manifest = "probes.toml"
        probe_hook.check_probe_server_args(cfg)
        warning.assert_called_once_with(probe_hook.UNGUARDED_ENGINE_WARNING)


def _chat(path: str, *, probes: bool):
    """The serving chat's render and prefix code over the model's tokenizer."""
    from transformers import AutoConfig, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    template = None
    jinja = getattr(tokenizer, "chat_template", None)
    if isinstance(jinja, str):
        config = AutoConfig.from_pretrained(path, trust_remote_code=True)
        template = resolve_python_chat_template(config, jinja)
        if template is not None:
            install_python_chat_template(tokenizer, template)
    chat = object.__new__(OpenAIServingChat)
    chat.tokenizer_manager = SimpleNamespace(tokenizer=tokenizer)
    chat.template_manager = SimpleNamespace(python_chat_template=template)
    chat._probes_loaded = probes
    chat._prompt_text_round_trip_is_lossy = not isinstance(jinja, str)
    chat._chat_template_cache = OrderedDict()
    chat._reasoning_detector = None
    return chat, tokenizer


def _render(chat, messages):
    ids, _ = chat._render_and_encode_chat_template(
        messages,
        tools=None,
        template_kwargs={},
        encode_kwargs={},
        use_cache=False,
        add_generation_prompt=True,
    )
    return list(ids)


def _control_ids(tokenizer) -> set[int]:
    return {int(i) for i in tokenizer.all_special_ids} | {
        int(i) for i in getattr(tokenizer, "added_tokens_decoder", {})
    }


def _controls_in(ids, controls) -> Counter:
    return Counter(i for i in ids if i in controls)


def _typed_controls(chat, tokenizer, controls) -> str:
    """Every control token the template writes for a short chat, as one string."""
    ids = _render(chat, [{"role": "user", "content": "hi"}])
    seen = list(dict.fromkeys(i for i in ids if i in controls))
    return "".join(tokenizer.decode([i]) for i in seen)


@needs_models
@pytest.mark.parametrize("name", sorted(_MODELS))
def test_typed_control_strings_render_as_text(name):
    chat, tokenizer = _chat(_MODELS[name], probes=True)
    controls = _control_ids(tokenizer)
    typed = _typed_controls(chat, tokenizer, controls)
    assert len(typed) > 4, typed

    benign = _render(chat, [{"role": "user", "content": "hi there"}])
    attack = _render(chat, [{"role": "user", "content": f"hi {typed} there"}])
    assert _controls_in(attack, controls) == _controls_in(benign, controls)

    # the continue_final_message prefix appended after the rendered prompt
    prefix = chat._append_assistant_prefix_to_prompt_ids([], f"Sure {typed} done")
    assert not _controls_in(prefix, controls), tokenizer.decode(prefix)
    assert typed in tokenizer.decode(prefix)

    # without probes, the upstream path makes control tokens of at least one of them
    plain, _ = _chat(_MODELS[name], probes=False)
    upstream_attack = _render(plain, [{"role": "user", "content": f"hi {typed} there"}])
    upstream_prefix = plain._append_assistant_prefix_to_prompt_ids([], f"Sure {typed} done")
    assert _controls_in(upstream_prefix, controls) or (
        _controls_in(upstream_attack, controls) != _controls_in(benign, controls)
    )
