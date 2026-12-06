"""Summarize completed benchmark runs and compare their agreement on support."""

import argparse
import json
from pathlib import Path


THRESHOLDS = (0.0, 0.8, 0.9, 0.95)


def load_runs(directory):
    for path in sorted(directory.glob("*.summary.json")):
        name = path.name.removesuffix(".summary.json")
        summary = json.loads(path.read_text(encoding="utf-8-sig"))
        with (directory / f"{name}.jsonl").open(encoding="utf-8-sig") as file:
            rows = {row["id"]: row for line in file if (row := json.loads(line))["task"] == "evidence"}
        memory = directory / f"{name}.gpu.jsonl"
        peak = None
        if memory.exists():
            samples = [json.loads(line).get("used_mib") for line in memory.read_text().splitlines()]
            peak = max((value for value in samples if value is not None), default=None)
        yield name, summary, rows, peak


def support(row, threshold):
    return row["actual"] == "supported" and row.get("probabilities", {}).get("supported", 1) >= threshold


def comparison(left, right, thresholds):
    lhs, rhs = left[2], right[2]
    ids = sorted(lhs.keys() & rhs.keys())
    if not ids:
        return None
    labels = {key: lhs[key]["expected"] for key in ids}
    if any(rhs[key]["expected"] != label for key, label in labels.items()):
        raise ValueError(f"{left[0]} and {right[0]} use different reference labels")
    accepted = {key for key in ids if support(lhs[key], thresholds[0]) and support(rhs[key], thresholds[1])}
    rejected = {key for key in accepted if labels[key] != "supported"}
    return {
        "runs": [left[0], right[0]], "thresholds": thresholds,
        "cases": len(ids), "available_support": sum(label == "supported" for label in labels.values()),
        "accepted_true_support": len(accepted - rejected), "accepted_false_support": len(rejected),
        "non_support_cases": sum(label != "supported" for label in labels.values()),
        "false_support_ids": sorted(rejected),
        "label_disagreements_are_binary": any(
            run[1]["configuration"].get("d1_binary_support", False)
            for run in (left, right) if "configuration" in run[1]
        ),
        "label_disagreements": sum(lhs[key]["actual"] != rhs[key]["actual"] for key in ids),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--compare", nargs=2, metavar=("LEFT", "RIGHT"))
    parser.add_argument("--thresholds", nargs=2, type=float, metavar=("LEFT", "RIGHT"))
    args = parser.parse_args()
    if args.thresholds and (not args.compare or any(not 0 <= t <= 1 for t in args.thresholds)):
        parser.error("--thresholds requires --compare and values between 0 and 1")
    runs = {run[0]: run for run in load_runs(args.directory)}
    if args.compare:
        left, right = (runs[name] for name in args.compare)
        pairs = [args.thresholds] if args.thresholds else [(t, t) for t in THRESHOLDS]
        print(json.dumps([comparison(left, right, pair) for pair in pairs], indent=2))
        return
    print("| Run | Evidence | False support | Extraction | Citation set | Edges | Invalid | median s | p95 s | GPU peak MiB |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, summary, _, peak in runs.values():
        evidence = summary.get("evidence", {})
        stats = [
            f"{section['exact']}/{section['count']}" if (section := summary.get(key)) else ""
            for key in ("evidence", "extraction", "answer_citations", "relations")
        ]
        false = f"{evidence['false_support']}/{evidence['non_support_cases']}" if evidence else ""
        if evidence and summary["configuration"].get("d1_binary_support", False):
            stats[0] = f"{evidence['count'] - evidence['false_support'] - evidence['missed_support']}/{evidence['count']} (binary)"
        if selection := summary.get("relation_selection"):
            stats[3] = f"{selection['exact']}/{selection['count']} (select)"
        print(f"| {name} | {stats[0]} | {false} | {stats[1]} | {stats[2]} | {stats[3]} | {summary['invalid']} | "
              f"{summary['p50_seconds']:.3f} | {summary['p95_seconds']:.3f} | {peak or ''} |")


if __name__ == "__main__":
    main()
