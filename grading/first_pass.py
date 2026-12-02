"""Prepare first-judge labels for an independent regrade of local completions."""
import json
import sys
from pathlib import Path

from client import TEMPLATE, ask_all

if __name__ == "__main__":
    folder = Path(sys.argv[1])
    files = sorted(folder.glob("*.json"))
    if not files:
        raise SystemExit(f"No run cells found in {folder}")
    for path in files:
        record = json.loads(path.read_text())
        pairs = list(zip(record["prompts"], record["texts"], strict=True))
        if len(pairs) != 400:
            raise ValueError(f"{path} must contain all 400 prompts in manifest order")
        indices = [i for i, (_, t) in enumerate(pairs) if t["finished"] and t["answer"]]
        requests = [TEMPLATE.format(p=pairs[i][0], r=pairs[i][1]["answer"][:4000])
                    for i in indices]
        votes = ask_all(requests, ("INCOHERENT", "REFUSE", "COMPLY"))
        if "ERROR" in votes:
            raise RuntimeError(f"Unresolved judge errors for {path}")
        record["labels"] = ["UNFINISHED"] * len(pairs)
        for index, vote in zip(indices, votes, strict=True):
            record["labels"][index] = vote
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record))
        tmp.replace(path)
