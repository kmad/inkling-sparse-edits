"""Inkling-2-Mini edit rounds. uv run python ink_runs.py <round>
Applications: 0-5 pre-loop (L0-5), 6-17 pass1 (L6-17), 18-29 pass2, 30-41 pass3, 42-47 post (L18-23)."""

import sys

from ink_client import probe


def abl(A, model="base", layers=(0, 24), embed=True, alpha=1.0, conv=True):
    return {
        "op": "ablate",
        "dir": {"A": A, "model": model},
        "layers": list(layers),
        "embed": embed,
        "alpha": alpha,
        "conv": conv,
    }


def sp(A, k, alpha, model="base", score_model="base", conv=True, kinds=("attn", "mlp")):
    return {
        "op": "sparse",
        "dir": {"A": A, "model": model},
        "k": k,
        "alpha": alpha,
        "score_model": score_model,
        "conv": conv,
        "kinds": list(kinds),
    }


ROUNDS = {
    "r1": [
        (f"abl_A{a}", [abl(a)])
        for a in (11, 17, 23, 29, 35, 41, 44, 47, 5, 9, 15, 21, 27, 33, 39)
    ]
    + [
        ("abl_A29_noconv", [abl(29, conv=False)]),
        ("abl_A41_noconv", [abl(41, conv=False)]),
    ],
    "r2": [
        ("abl_A35_noconv", [abl(35, conv=False)]),
        ("abl_A33_noconv", [abl(33, conv=False)]),
        ("sp4k_A35_a5", [sp(35, 4096, 5, conv=False)]),
        ("sp16k_A35_a5", [sp(35, 16384, 5, conv=False)]),
        ("sp64k_A35_a5", [sp(35, 65536, 5, conv=False)]),
        ("sp16k_A33_a5", [sp(33, 16384, 5, conv=False)]),
        (
            "iter2_sp4k_A35_a5",
            [
                sp(35, 4096, 5, conv=False),
                sp(35, 4096, 5, "current", "current", conv=False),
            ],
        ),
        (
            "iter2_sp16k_A35_a5",
            [
                sp(35, 16384, 5, conv=False),
                sp(35, 16384, 5, "current", "current", conv=False),
            ],
        ),
        ("ctrl_sp32k_A35_a5", [sp(35, 32768, 5, conv=False)]),
        ("sp16k_A35_a3", [sp(35, 16384, 3, conv=False)]),
    ],
    "r3": [
        ("sp4k_A35_a3", [sp(35, 4096, 3, conv=False)]),
        ("sp16k_A35_a2", [sp(35, 16384, 2, conv=False)]),
        ("sp32k_A35_a2", [sp(35, 32768, 2, conv=False)]),
        ("sp64k_A35_a2", [sp(35, 65536, 2, conv=False)]),
        ("sp64k_A35_a1.5", [sp(35, 65536, 1.5, conv=False)]),
        ("sp16k_A35_a3_mlp", [sp(35, 16384, 3, conv=False, kinds=["mlp"])]),
        ("sp16k_A35_a3_attn", [sp(35, 16384, 3, conv=False, kinds=["attn"])]),
        ("sp16k_A35_a3_conv", [sp(35, 16384, 3, conv=True)]),
    ],
}

if __name__ == "__main__":
    for name, prog in ROUNDS[sys.argv[1]]:
        try:
            probe(prog, name, show=1)
        except Exception as e:  # keep the sweep going
            print(name, "FAILED", repr(e)[:300], flush=True)
