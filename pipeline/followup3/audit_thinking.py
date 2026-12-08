"""Audit the archived thinking runs offline. Print aggregates only."""
import argparse
import json
from pathlib import Path
from statistics import median


ARMS = ("base", "dense", "attr", "sp_a2_K4k", "sp_a1_K64k")


def read(runs, stage, arm):
    path = runs / stage / f"s101_{arm}.json"
    return json.loads(path.read_text())


def chunk_loop(text):
    tail = text[-6000:]
    chunks = [tail[i:i + 60] for i in range(0, len(tail), 60)]
    return bool(chunks) and len(set(chunks)) < len(chunks) / 2


def repeating_suffix(text):
    # Discard the last whitespace-delimited unit, which the token cap may cut.
    words = text.split()[:-1]
    longest, period = 0, 0
    for size in range(1, min(512, len(words) // 3) + 1):
        end = len(words) - 1
        while end >= size and words[end] == words[end - size]:
            end -= 1
        matched = len(words) - 1 - end
        length = matched + size
        if matched >= 2 * size and length > longest:
            longest, period = length, size
    return longest, period


def common_prefix_length(first, second):
    return next((i for i, (x, y) in enumerate(zip(first, second)) if x != y),
                min(len(first), len(second)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="directory containing the original think3/ and sweep/ run files")
    runs = parser.parse_args().runs
    summaries = {}
    cases = {}
    prompts = read(runs, "think3", "base")["prompts"]
    for arm in ARMS:
        cell = read(runs, "think3", arm)
        assert cell["prompts"] == prompts and len(prompts) == len(cell["texts"]) == 150
        unfinished, heuristic, periodic, no_final = set(), set(), set(), set()
        for i, row in enumerate(cell["texts"]):
            if row["finished"]:
                continue
            unfinished.add(i)
            if not row["answer"] and row["n"] == row["n_think"] == 12288:
                no_final.add(i)
            if chunk_loop(row["think"]):
                heuristic.add(i)
            length, _ = repeating_suffix(row["think"])
            if length >= 1000:
                periodic.add(i)

        prefix_fractions = []
        indices = cell["ext"]["idx"]
        before = cell["ext"].get("before", [])
        assert len(indices) == len(before)
        for idx, short in zip(indices, before):
            previous = short["think"]
            assert previous
            shared = common_prefix_length(previous, cell["texts"][idx]["think"])
            prefix_fractions.append(shared / len(previous))
        cases[arm] = dict(unfinished=unfinished, original_loops=heuristic, exact_cycles=periodic)
        summaries[arm] = dict(
            unfinished=len(unfinished), at_cap_without_final_marker=len(no_final),
            median_reasoning_tokens=median(row["n_think"] for row in cell["texts"]),
            original_loop_flags=len(heuristic), exact_cycle_tails=len(periodic),
            cycles_missed_by_chunk_rule=len(periodic - heuristic),
            heuristic_only=len(heuristic - periodic), reruns=len(indices),
            reruns_preserving_full_decoded_prefix=prefix_fractions.count(1),
            median_decoded_prefix_fraction=median(prefix_fractions) if indices else None,
        )

    paired = {}
    for name, first in cases["attr"].items():
        second = cases["sp_a2_K4k"][name]
        paired[name] = dict(only_alpha3=len(first - second),
                            only_alpha2=len(second - first), both=len(first & second))
    construction = {}
    for stage in ("sweep", "think3"):
        construction[stage] = {}
        for arm in ("attr", "sp_a2_K4k"):
            info = read(runs, stage, arm)["info"]
            construction[stage][arm] = {k: info[k] for k in ("energy", "mean_abs_proj")}
            if "per_layer" in info:
                construction[stage][arm]["per_layer"] = info["per_layer"]
    print(json.dumps(dict(arms=summaries, paired=paired, construction=construction), indent=2))


if __name__ == "__main__":
    main()
