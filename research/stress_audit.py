"""Reproduce the read-only quality audit of the Dec 5–6 wide cascade replay."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from research.holdout_score import score
from research.stress_report import database_checks, read_runs, summarize


# Single-reviewer labels keyed by one-based session and hypothesis positions.
# useful, repeat (earlier useful proposition), marginal, error, off_topic.
SAMPLE = (
    {(9, 3): "off_topic", (2, 9): "error", (8, 5): "useful", (16, 1): "error",
     (18, 9): "off_topic", (17, 7): "error", (18, 8): "off_topic", (17, 8): "error"},
    {(31, 1): "error", (33, 6): "repeat", (28, 1): "marginal", (30, 3): "error",
     (21, 3): "error", (33, 1): "repeat", (28, 4): "error", (30, 7): "error"},
    {(6, 6): "error", (18, 15): "off_topic", (17, 14): "error", (9, 13): "repeat",
     (5, 9): "error", (18, 14): "off_topic", (11, 11): "error", (11, 8): "error"},
    {(19, 14): "error", (35, 10): "error", (33, 13): "repeat", (21, 10): "marginal",
     (35, 13): "error", (32, 6): "error", (30, 13): "error", (33, 16): "repeat"},
    {(14, 11): "error", (9, 20): "repeat", (17, 21): "marginal", (9, 19): "repeat",
     (10, 15): "error", (18, 24): "off_topic", (11, 13): "error", (10, 16): "error"},
    {(32, 10): "marginal", (20, 24): "error", (30, 17): "error", (33, 20): "error",
     (32, 15): "error", (27, 23): "error", (32, 16): "error", (20, 23): "error"},
)

# Label individual passage/claim pairs, not whether the hypothesis is true.
FULL = {15, 16, 31, 32, 44, 45, 46}
NOT_ESTABLISHED = {4, 7, 17, 20, 21, 25, 47, 48}
REVIEWED_SHA256 = "f1df1c74ea88e15dd9a0418d682a71d0e96b3eda79d5f6a523687438ef075bf0"


def key(pair):
    return hashlib.sha256(f"stress-audit-v1:{pair[0]}:{pair[1]}".encode()).digest()


def review_material(rows):
    samples = []
    for band, (lo, hi) in enumerate(((1, 3), (4, 6), (7, 8))):
        for half in range(2):
            pool = {(i, j): h for i, row in enumerate(rows, 1) if half * 18 < i <= (half + 1) * 18
                    for j, h in enumerate(row["hypotheses"], 1) if lo <= h["depth"] <= hi}
            selected = sorted(pool, key=key)[:8]
            labels = SAMPLE[band * 2 + half]
            if set(selected) != labels.keys():
                raise ValueError("Replay does not match the reviewed sample")
            samples.append({"pass": half + 1, "depth_band": [lo, hi], "population": len(pool),
                            "counts": dict(Counter(labels.values())),
                            "reviewed": [{"session": i, "hypothesis": j, "label": labels[i, j],
                                          "root": rows[i - 1]["query"], **pool[i, j]} for i, j in selected]})
    leads = [(i, lead) for i, row in enumerate(rows, 1) for lead in row["evidence_leads"]]
    if len(leads) != 48:
        raise ValueError("Expected the 48 reviewed evidence signals")
    annotated = [{"index": n, "session": i, **lead,
                  "review": "aligned" if n in FULL else "not_established" if n in NOT_ESTABLISHED else "partial"}
                 for n, (i, lead) in enumerate(leads, 1)]
    return samples, annotated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--details", action="store_true", help="Print sampled hypotheses and reviewed evidence pairs")
    args = parser.parse_args()
    runs = args.root / "runs.jsonl"
    with runs.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != REVIEWED_SHA256:
            parser.error("The manual labels apply only to the reviewed runs.jsonl artifact")
    rows = read_runs(runs)
    if len(rows) != 36 or any(a["query"] != b["query"] for a, b in zip(rows[:18], rows[18:], strict=True)):
        parser.error("Expected the completed two-pass, 36-session stress replay")
    samples, leads = review_material(rows)
    times = sorted(row["seconds"] for row in rows)
    stages = [stage for row in rows for stage in row["result"]["cascade"]["stages"] if "candidates" in stage]
    depths = []
    for lo, hi in ((1, 3), (4, 6), (7, 8)):
        selected = [stage for stage in stages if lo <= stage["depth"] <= hi]
        depths.append({"levels": [lo, hi], "drafts": sum(len(stage["candidates"]) for stage in selected),
                       "saved": sum(stage["hypotheses"] for stage in selected),
                       "seconds": round(sum(stage["seconds"] for stage in selected), 1)})
    result = {"query_time_seconds": {"min": times[0], "median": median(times),
                                     "p90_nearest_rank": times[math.ceil(0.9 * len(times)) - 1], "max": times[-1]},
              "passes": summarize(rows, 18), "depth_cost": depths,
              "root_quote_checks_passed": [sum(item["pass"] for item in score(rows[i:i + 12])) for i in (0, 18)],
              "evidence_review": dict(Counter(lead["review"] for lead in leads)),
              "sample_review": dict(Counter(h["label"] for group in samples for h in group["reviewed"])),
              "database": database_checks(args.root / "store/knowledge.sqlite3")}
    if args.details:
        result.update(strata=samples, reviewed_evidence=leads)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
