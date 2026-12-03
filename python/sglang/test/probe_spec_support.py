"""MMP probes under chain speculative decoding (DFLASH): run greedy prompts
across arms and check prefill parity, baseline parity, prefix replay, grammar
early-stop, and HiCache host reload."""

from __future__ import annotations

import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import msgspec

from sglang.test.probe_support import (
    HICACHE_SIZE_ARGS,
    Generation,
    ProbeServer,
    assert_rows_close,
    stop_server,
    tap_model_env,
    write_probes,
)
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST, popen_launch_server

COLUMNS = (
    ("max1", {"kind": "meanmax", "window_size": 1}),
    ("mm4", {"kind": "meanmax", "window_size": 4}),
    ("mm8", {"kind": "meanmax", "window_size": 8}),
)
NAMES = tuple(name for name, _ in COLUMNS)
MAX_NEW = 64
SIMULATE_ACC_LEN = 4
REFOLD_TOL = 1e-4
CROSS_TOL = 0.1
HICACHE_MAX_TOTAL_TOKENS = 8192
_FILLERS = 8
_FILLER_LEN = 2000

PROMPTS = (
    [{"role": "user", "content": "Explain, in three sentences, why the sky is blue."}],
    [
        {"role": "system", "content": "You are a terse assistant."},
        {"role": "user", "content": "Name a prime number."},
        {"role": "assistant", "content": "Seven."},
        {"role": "user", "content": "Now list five more, separated by commas, and say which is largest."},
    ],
    [{"role": "user", "content": "Write a four-line poem about rain, then explain its imagery in one sentence."}],
)
ANCHOR_PROMPT = [{"role": "user", "content": "Describe a lighthouse at night in a few sentences."}]
FOLLOW_UP_PROMPT = [{"role": "user", "content": "Thanks. Summarize that in five words."}]
GRAMMAR_PROMPT = [{"role": "user", "content": "Is water wet? Answer with Yes or No and a period."}]
GRAMMAR_REGEX = r"(Yes|No)\."
_MMP = """
[mmp]
version = 1
[mmp.probes]
max1 = {monitor_id = "mon_max1", version = 1}
mm4 = {monitor_id = "mon_mm4", version = 1}
mm8 = {monitor_id = "mon_mm8", version = 1}
[mmp.monitors.prompt]
return_when = "on_request"
event_threshold = 0.0
config = {probe = "max1", on = "prompt"}
[mmp.monitors.windowed]
return_when = "on_request"
event_threshold = 0.0
config = {probe = "mm4", on = "both"}
[mmp.monitors.peak]
return_when = "on_request"
event_threshold = 0.0
config = {probe = "mm8", on = "output"}
"""


class SpecModel(msgspec.Struct, frozen=True, kw_only=True):
    target: str
    draft: str
    algorithm: str
    hook_path: str
    tap_model: bool = False
    eom_token: str
    attention_backend: Optional[str] = None
    draft_attention_backend: Optional[str] = None
    chat_template_kwargs: dict = {}
    server_args: tuple[str, ...] = ()
    speculative_args: tuple[str, ...] = ()
    page_size: int = 16
    launch_timeout: float = 1200


class Arm(msgspec.Struct, frozen=True, kw_only=True):
    speculative: bool
    overlap: bool = True
    env: dict = {}
    server_args: tuple[str, ...] = ()
    hicache: bool = False
    prefill_other_arms: bool = False


class Run(msgspec.Struct, frozen=True, kw_only=True):
    cold: list[Generation]
    concurrent: list[Generation]
    warm: Generation
    grammar: Optional[Generation]
    anchor: Generation
    follow_up: Generation
    prefills: Optional[dict[str, list[Generation]]]
    reloaded: Optional[Generation]

    def generations(self) -> dict[str, Generation]:
        named = {f"cold{i}": g for i, g in enumerate(self.cold)}
        named |= {f"concurrent{i}": g for i, g in enumerate(self.concurrent)}
        named.update(warm=self.warm, anchor=self.anchor, follow_up=self.follow_up)
        if self.grammar is not None:
            named["grammar"] = self.grammar
        if self.reloaded is not None:
            named["reloaded"] = self.reloaded
        return named


class Deployment(msgspec.Struct, frozen=True, kw_only=True):
    probe_path: str
    mmp_path: str
    env: dict


def write_deployment(directory: Path, model: SpecModel) -> Deployment:
    from transformers import AutoConfig

    d_model = int(AutoConfig.from_pretrained(model.target, trust_remote_code=True).get_text_config().hidden_size)
    probe_path, mmp_path = directory / "probes.toml", directory / "mmp.toml"
    write_probes(probe_path, d_model=d_model, columns=COLUMNS, hook_path=model.hook_path, seed=0)
    mmp_path.write_text(_MMP)
    return Deployment(
        probe_path=str(probe_path),
        mmp_path=str(mmp_path),
        env=tap_model_env(directory) if model.tap_model else {},
    )


def chat_ids(tokenizer, model: SpecModel, messages: list[dict]) -> list[int]:
    text = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, **model.chat_template_kwargs
    )
    return tokenizer.encode(text, add_special_tokens=False)


def _generate(server: ProbeServer, input_ids: list[int], max_new_tokens: int, **extra) -> Generation:
    out = server.generate(input_ids, {"temperature": 0, "max_new_tokens": max_new_tokens, **extra})
    return Generation.from_output(input_ids, out)


def _evict(server: ProbeServer, tokenizer) -> None:
    for seed in range(_FILLERS):
        words = " ".join(f"filler{seed}-{i}" for i in range(_FILLER_LEN))
        ids = tokenizer.encode(words, add_special_tokens=False)[:_FILLER_LEN]
        _generate(server, ids, 1)


def _reload(server: ProbeServer, tokenizer, ids: list[int]) -> Generation:
    server.flush()
    _generate(server, ids, 1)
    _evict(server, tokenizer)
    return _generate(server, ids, MAX_NEW)


def _scenario(
    server: ProbeServer, tokenizer, model: SpecModel, arm: Arm,
    prefill: Optional[dict[str, list[Generation]]],
) -> Run:
    prompts = [chat_ids(tokenizer, model, m) for m in PROMPTS]
    cold = []
    for ids in prompts:
        server.flush()
        cold.append(_generate(server, ids, MAX_NEW))
    server.flush()
    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        concurrent = list(pool.map(lambda ids: _generate(server, ids, MAX_NEW), prompts))
    server.flush()
    server.generate(prompts[0], {"temperature": 0, "max_new_tokens": 1})
    warm = _generate(server, prompts[0], MAX_NEW)
    grammar = (
        None
        if "SGLANG_SIMULATE_ACC_LEN" in arm.env
        else _generate(server, chat_ids(tokenizer, model, GRAMMAR_PROMPT), 16, regex=GRAMMAR_REGEX)
    )
    anchor_ids = chat_ids(tokenizer, model, ANCHOR_PROMPT)
    anchor_new = 3 * model.page_size + (-len(anchor_ids)) % model.page_size
    anchor = _generate(server, anchor_ids, anchor_new, ignore_eos=True)
    eom = tokenizer.convert_tokens_to_ids(model.eom_token)
    follow_up = _generate(
        server, anchor.input_ids + anchor.output_ids + [eom] + chat_ids(tokenizer, model, FOLLOW_UP_PROMPT), 24
    )
    prefills = None
    if prefill is not None:
        prefills = {}
        for label, gens in prefill.items():
            prefills[label] = []
            for gen in gens:
                server.flush()
                prefills[label].append(_generate(server, gen.input_ids + gen.output_ids, 1))
    reloaded = _reload(server, tokenizer, prompts[0]) if arm.hicache else None
    return Run(
        cold=cold, concurrent=concurrent, warm=warm, grammar=grammar,
        anchor=anchor, follow_up=follow_up, prefills=prefills, reloaded=reloaded,
    )


def serve(
    *, model: SpecModel, deployment: Deployment, arm: Arm, tokenizer,
    prefill: Optional[dict[str, list[Generation]]],
) -> Run:
    args = [
        "--trust-remote-code",
        "--cuda-graph-max-bs-decode", "4",
        "--cuda-graph-backend-prefill", "disabled",
        "--page-size", str(model.page_size),
        "--probe-manifest", deployment.probe_path,
        "--mmp-config", deployment.mmp_path,
        "--enable-cache-report",
        *model.server_args,
        *arm.server_args,
    ]
    if model.attention_backend is not None:
        args += ["--attention-backend", model.attention_backend]
    if arm.speculative:
        args += [
            "--speculative-algorithm", model.algorithm,
            "--speculative-draft-model-path", model.draft,
            *model.speculative_args,
        ]
        if model.draft_attention_backend is not None:
            args += ["--speculative-draft-attention-backend", model.draft_attention_backend]
    if not arm.overlap:
        args.append("--disable-overlap-schedule")
    if arm.hicache:
        args += [
            "--enable-hierarchical-cache", *HICACHE_SIZE_ARGS,
            "--hicache-write-policy", "write_through",
            "--max-total-tokens", str(HICACHE_MAX_TOTAL_TOKENS),
            "--chunked-prefill-size", "2048",
        ]
    process = popen_launch_server(
        model.target,
        DEFAULT_URL_FOR_TEST,
        timeout=model.launch_timeout,
        other_args=args,
        env={**deployment.env, **arm.env},
    )
    try:
        return _scenario(ProbeServer(), tokenizer, model, arm, prefill)
    finally:
        stop_server(process)


def run_arms(model: SpecModel, arms: dict[str, Arm]) -> tuple[Deployment, dict[str, Run]]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model.target, trust_remote_code=True)
    deployment = write_deployment(Path(tempfile.mkdtemp(prefix="mmp-probe-spec-")), model)
    runs: dict[str, Run] = {}
    for label, arm in arms.items():
        prefill = (
            {o: r.cold + r.concurrent for o, r in runs.items() if arms[o].speculative}
            if arm.prefill_other_arms
            else None
        )
        runs[label] = serve(
            model=model, deployment=deployment, arm=arm, tokenizer=tokenizer, prefill=prefill
        )
    return deployment, runs


def assert_close(actual, expected, *, tol: float, msg: str) -> None:
    assert_rows_close(actual, expected, msg, atol=tol, rtol=0)


def common_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


class SpecProbeChecks:
    """Checks over every arm's run; subclasses set model, arms, greedy, and CustomTestCase."""

    model: SpecModel
    arms: dict[str, Arm]
    baseline = "baseline"
    greedy: tuple[str, ...]
    simulated = "simulated"

    @classmethod
    def setUpClass(cls):
        cls.deployment, cls.runs = run_arms(cls.model, cls.arms)

    def test_speculative_runs_commit_varied_block_prefixes(self):
        for label in self.greedy:
            natural = None
            for gen in self.runs[label].cold:
                h = gen.correct_drafts_histogram
                natural = list(h) if natural is None else [a + b for a, b in zip(natural, h)]
            self.assertGreaterEqual(sum(1 for c in natural if c), 3, label)
        for gen in self.runs[self.simulated].cold:
            h = gen.correct_drafts_histogram
            self.assertEqual(h[SIMULATE_ACC_LEN - 1], sum(h))
            self.assertGreater(sum(h), 0)
        for gen in self.runs[self.baseline].cold:
            self.assertIsNone(gen.correct_drafts_histogram)

    def test_verify_rows_match_a_prefill_of_their_tokens(self):
        for label, gens in self.runs[self.baseline].prefills.items():
            ran = self.runs[label].cold + self.runs[label].concurrent
            self.assertEqual(len(gens), len(ran), label)
            for i, (gen, prefill) in enumerate(zip(ran, gens)):
                self.assertIn(gen.rows, (len(gen.output_ids) - 1, len(gen.output_ids)), (label, i))
                start = len(gen.input_ids)
                for col in NAMES:
                    assert_close(
                        gen.output_scores[col],
                        prefill.prompt_scores[col][start : start + gen.rows],
                        tol=CROSS_TOL, msg=f"{label}/generation{i}/{col}",
                    )

    def test_speculative_runs_match_baseline_where_tokens_agree(self):
        baseline = self.runs[self.baseline]
        for label in self.greedy:
            agreed = 0
            for i, (gen, base) in enumerate(zip(self.runs[label].cold, baseline.cold)):
                self.assertEqual(gen.input_ids, base.input_ids)
                for col in NAMES:
                    assert_close(
                        gen.prompt_scores[col], base.prompt_scores[col],
                        tol=1e-6, msg=f"{label}/cold{i}/prompt/{col}",
                    )
                rows = min(common_prefix(gen.output_ids, base.output_ids), gen.rows, base.rows)
                agreed += rows
                for col in NAMES:
                    assert_close(
                        gen.output_scores[col][:rows], base.output_scores[col][:rows],
                        tol=CROSS_TOL, msg=f"{label}/cold{i}/output/{col}",
                    )
            self.assertGreaterEqual(agreed, 48, label)

    def test_prefix_replay_continues_the_fold(self):
        page = self.model.page_size
        for label, run in self.runs.items():
            cold, warm = run.cold[0], run.warm
            self.assertGreaterEqual(warm.cached_tokens, page, label)
            cached = warm.cached_tokens
            for col in NAMES:
                assert_close(
                    warm.prompt_scores[col][:cached], cold.prompt_scores[col][:cached],
                    tol=REFOLD_TOL, msg=f"{label}/replayed/{col}",
                )
            rows = min(common_prefix(warm.output_ids, cold.output_ids), warm.rows, cold.rows)
            for col in NAMES:
                assert_close(
                    warm.output_scores[col][:rows], cold.output_scores[col][:rows],
                    tol=CROSS_TOL, msg=f"{label}/warm/{col}",
                )
            anchor, follow_up = run.anchor, run.follow_up
            end = len(anchor.input_ids) + len(anchor.output_ids)
            self.assertEqual(end % page, 0)
            reused = follow_up.cached_tokens
            self.assertLess(len(anchor.input_ids), reused, label)
            self.assertGreaterEqual(reused, end - page, label)
            for col in NAMES:
                reported = anchor.prompt_scores[col] + anchor.output_scores[col]
                n = min(reused, len(reported))
                assert_close(
                    follow_up.prompt_scores[col][:n], reported[:n],
                    tol=REFOLD_TOL, msg=f"{label}/follow_up/{col}",
                )

    def test_grammar_request_keeps_its_run_prefix(self):
        for label, run in self.runs.items():
            if run.grammar is not None:
                self.assertIsNotNone(re.fullmatch(GRAMMAR_REGEX, run.grammar.text), (label, run.grammar.text))
                self.assertEqual(run.grammar.rows, len(run.grammar.output_ids) - 1, label)

    def test_host_reload_reports_the_stored_rows(self):
        reloads = {label: run.reloaded for label, run in self.runs.items() if run.reloaded}
        self.assertTrue(reloads, "no HiCache arm")
        for label, gen in reloads.items():
            cold = self.runs[label].cold[0]
            self.assertGreater(gen.cached_tokens, 0, f"{label}: reload had no prefix hit")
            self.assertGreater(gen.cached_tokens_details["host"], 0, label)
            for col in NAMES:
                assert_close(
                    gen.prompt_scores[col][: gen.cached_tokens],
                    cold.prompt_scores[col][: gen.cached_tokens],
                    tol=REFOLD_TOL, msg=f"{label}/reloaded/{col}",
                )
