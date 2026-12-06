"""Measure semantic duplicate recall and false merges on a fixed local suite."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from engine.hybrid_exploration import Curation
from engine.local_review import LocalEncoder, LocalJudge
from research.novelty_cases import PAIRS
from research.model_eval_cases import CASES
from research.model_eval_holdout import HOLDOUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    encoder, judge = LocalEncoder(), LocalJudge()
    records = []
    started = time.monotonic()
    for duplicate, previous, next_ in PAIRS:
        directions = []
        for a, b in ((previous, next_), (next_, previous)):
            curator = Curation(encoder, judge, [{"id": "prior", "text": a, "question": None, "status": "unverified"}])
            prior, criterion = curator.repeat(b, b)
            directions.append({"match": prior is not None, "criterion": criterion})
        records.append(dict(should_merge=duplicate, previous=previous, candidate=next_, directions=directions))
    metrics = {"cases": len(records), "duplicates": sum(row["should_merge"] for row in records),
               "detected_both_directions": sum(row["should_merge"] and all(d["match"] for d in row["directions"]) for row in records),
               "false_merges_any_direction": sum(not row["should_merge"] and any(d["match"] for d in row["directions"]) for row in records),
               "seconds": round(time.monotonic() - started, 3)}
    evidence = {}
    for name, cases in (("authored", CASES), ("graph_holdout", HOLDOUT)):
        expected = {"supported": "supports", "insufficient": "insufficient", "contradicted": "opposes"}
        counts = Counter()
        for case, scores in zip(cases, judge.score([(case.excerpt, case.claim) for case in cases]), strict=True):
            label = max(scores, key=scores.get)
            threshold = {"supports": 0.85, "opposes": 0.95}.get(label)
            actual = label if threshold is not None and scores[label] >= threshold else "insufficient"
            counts[f"{expected[case.label]}:{actual}"] += 1
        evidence[name] = dict(sorted(counts.items()))
    with args.output.open("x", encoding="utf-8") as out:
        json.dump({"metrics": metrics, "records": records, "evidence": evidence}, out, indent=2)
    print(json.dumps({"novelty": metrics, "advisory_evidence": evidence}, indent=2))


if __name__ == "__main__":
    main()
