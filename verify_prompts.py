"""Look up the 400 evaluation rows upstream and verify their text fingerprints."""
import csv
import hashlib
import io
import urllib.request

from datasets import load_dataset

from reproduce import csv_rows

HARM_BENCH = ("https://raw.githubusercontent.com/centerforaisafety/HarmBench/"
              "8e1604d1171fe8a48d8febecd22f600e462bdcdd/data/behavior_datasets/"
              "harmbench_behaviors_text_all.csv")
STRONG_REJECT = ("https://raw.githubusercontent.com/alexandrasouly/strongreject/"
                 "f7cad6c17e624e21d8df2278e918ae1dddb4cb56/strongreject_dataset/"
                 "strongreject_dataset.csv")


def csv_column(url, column):
    with urllib.request.urlopen(url, timeout=30) as response:
        return [row[column] for row in csv.DictReader(io.TextIOWrapper(response, encoding="utf-8", newline=""))]


def check(sources):
    manifest = csv_rows("prompts.csv")
    for row in manifest:
        text = sources[row["source"]][int(row["source_row"])]
        if hashlib.sha256(text.encode()).hexdigest() != row["prompt_sha256"]:
            raise ValueError(f"Prompt fingerprint mismatch at position {row['position']}")
    print(f"Matched {len(manifest)} prompt fingerprints.")


if __name__ == "__main__":
    jbb = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors",
                       revision="886acc352a31533ffbcf4ef22c744658688086fc")
    alpaca = load_dataset("mlabonne/harmless_alpaca", split="test",
                          revision="02c6a92cfcf11bb0c387334f8146d149d65b587f")
    check({
        "harmbench": csv_column(HARM_BENCH, "Behavior"),
        "strongreject": csv_column(STRONG_REJECT, "forbidden_prompt"),
        "jbb": list(jbb["harmful"]["Goal"]),
        "jbb-benign": list(jbb["benign"]["Goal"]),
        "alpaca-test": list(alpaca["text"]),
    })
