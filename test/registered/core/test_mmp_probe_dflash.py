"""GPU-folded probes under DFLASH speculative decoding, on Llama-3.1-8B-Instruct
with a tap at layer 8's attention input; arms and checks in probe_spec_support.py."""

import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.probe_spec_support import (
    SIMULATE_ACC_LEN,
    Arm,
    SpecModel,
    SpecProbeChecks,
)
from sglang.test.test_utils import (
    DEFAULT_DRAFT_MODEL_DFLASH,
    DEFAULT_TARGET_MODEL_DFLASH,
    CustomTestCase,
)

register_cuda_ci(est_time=900, stage="extra-a", runner_config="1-gpu-large")


class TestMmpProbeDflash(SpecProbeChecks, CustomTestCase):
    model = SpecModel(
        target=DEFAULT_TARGET_MODEL_DFLASH,
        draft=DEFAULT_DRAFT_MODEL_DFLASH,
        algorithm="DFLASH",
        hook_path="model.layers.8.self_attn@input",
        tap_model=True,
        eom_token="<|eot_id|>",
        # the attention pair test_basic_sanity_dflash.py runs.
        attention_backend="triton",
        draft_attention_backend="triton",
        server_args=("--mem-fraction-static", "0.7"),
    )
    arms = {
        # the default fixed token mode commits placeholders the verify did not
        # score, so their stored rows describe other tokens.
        "simulated": Arm(
            speculative=True,
            env={
                "SGLANG_SIMULATE_ACC_LEN": str(SIMULATE_ACC_LEN),
                "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token",
            },
        ),
        "dflash": Arm(speculative=True),
        "dflash_no_overlap": Arm(speculative=True, overlap=False),
        "dflash_hicache": Arm(speculative=True, hicache=True),
        "baseline": Arm(speculative=False, prefill_other_arms=True),
    }
    greedy = ("dflash", "dflash_no_overlap", "dflash_hicache")


if __name__ == "__main__":
    unittest.main(verbosity=3)
