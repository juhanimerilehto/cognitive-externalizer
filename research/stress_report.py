"""Summarize a completed or in-progress stress replay without opening models."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3


def read_runs(path):
    # A writer may be flushing a record while the report is requested.
    data = path.read_text(encoding="utf-8")
    if data and not data.endswith("\n"):
        data = data.rsplit("\n", 1)[0] if "\n" in data else ""
    return [json.loads(line) for line in data.splitlines()]


def summarize(rows, pass_size):
    result = []
    for offset in range(0, len(rows), pass_size):
        subset = rows[offset:offset + pass_size]
        cascades = [row["result"].get("cascade", {}) for row in subset]
        stages = [stage for cascade in cascades for stage in cascade.get("stages", [])]
        decisions = Counter(candidate["decision"] for stage in stages for candidate in stage.get("candidates", []))
        depths = Counter(cascade.get("reached_depth", 0) for cascade in cascades)
        new_by_level = Counter(item["depth"] for row in subset for item in row["hypotheses"])
        result.append({"pass": offset // pass_size + 1, "sessions": len(subset),
                       "seconds": round(sum(row["seconds"] for row in subset), 2),
                       "reached_depths": dict(sorted(depths.items())),
                       "accepted_by_level": dict(sorted(new_by_level.items())),
                       "retries": sum(stage.get("attempt", 1) > 1 and "generation_slots" in stage for stage in stages),
                       "rescued_levels": sum(stage.get("attempt", 1) > 1 and stage.get("new_question_branches", 0) > 0
                                             for stage in stages),
                       "generation_attempts": sum(stage.get("generation_slots", 0) for stage in stages),
                       "peak_in_flight": max((stage.get("peak_in_flight", 1) for stage in stages), default=0),
                       "decisions": dict(decisions),
                       "signals": sum(len(row.get("evidence_leads", ())) for row in subset)})
    return result


def database_checks(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        return {"integrity": db.execute("PRAGMA quick_check").fetchone()[0],
                "foreign_key_errors": len(db.execute("PRAGMA foreign_key_check").fetchall()),
                "offset_errors": sum(text[start:end] != quote for text, start, end, quote in db.execute(
                    "SELECT s.text,e.start,e.end,e.text FROM excerpts e JOIN sources s ON e.source_id=s.id")),
                "lineage_errors": db.execute(
                    """SELECT count(*) FROM exploration e LEFT JOIN exploration p
                         ON e.session_id=p.session_id AND e.parent=p.child
                       WHERE (e.depth>1 AND (p.depth IS NULL OR p.depth+1<>e.depth))
                          OR (e.depth=1 AND p.depth IS NOT NULL)"""
                ).fetchone()[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pass-size", type=int, default=18)
    args = parser.parse_args()
    if args.pass_size < 1:
        parser.error("--pass-size must be positive")
    rows = read_runs(args.output / "runs.jsonl")
    print(json.dumps({"complete": (args.output / "summary.json").is_file(),
                      "passes": summarize(rows, args.pass_size),
                      "database": database_checks(args.output / "store/knowledge.sqlite3")}, indent=2))


if __name__ == "__main__":
    main()
