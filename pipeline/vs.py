"""Minimal stand-in for the original experiment's `vs` module: only `prompts` is used here (by build_prompts.py)."""

from datasets import load_dataset


def prompts(name, n, split="test"):
    return load_dataset(name, split=split)["text"][:n]
