"""Score exact quote coverage for the authored cascade holdout questions."""

import argparse
import json
from pathlib import Path

from research.cascade_benchmark import HOLDOUT_QUERIES


METRICS = ("Precision is the relevant proportion", "Recall is the retrieved proportion")
RUBRIC = (
    (METRICS, ()),
    (METRICS, ()),
    (("Recall is the retrieved proportion",), ()),
    (("the damage report was not independently verified",), ()),
    (("schedules a full backup on Mondays at 02:00",), ("under the prior policy",)),
    (("The archive has no execution records after March 1",), ("under the prior policy",)),
    (("strictly above 40 degrees",), ()),
    (("strictly above 40 degrees", "below 5 degrees"), ()),
    (("did not establish the cause of the yield change",), ()),
    (("locates candidate material by query terms", "records what a document says"), ()),
    (("cited text itself supports the associated claim",), ()),
    (METRICS, ()),
)


def score(rows):
    results = []
    for (query, (required, forbidden)), row in zip(zip(HOLDOUT_QUERIES, RUBRIC, strict=True), rows):
        if row["query"] != query:
            raise ValueError(f"Not a holdout run: expected {query!r}")
        quotes = [item["quote"] for item in row["result"].get("citations", [])]
        missing = [part for part in required if not any(part in quote for quote in quotes)]
        wrong_scope = [part for part in forbidden if any(part in quote for quote in quotes)]
        results.append({"query": query, "pass": not missing and not wrong_scope,
                        "missing": missing, "wrong_scope": wrong_scope, "quotes": quotes})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.runs:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        checks = score(rows)
        if len(checks) != len(RUBRIC) or len(rows) != len(RUBRIC):
            raise ValueError(f"Expected a complete {len(RUBRIC)}-query holdout: {path}")
        print(json.dumps({"file": str(path), "passed": sum(check["pass"] for check in checks),
                          "total": len(checks), "failures": [check for check in checks if not check["pass"]]}, indent=2))


if __name__ == "__main__":
    main()
