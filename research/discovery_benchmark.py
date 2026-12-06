"""Replay labelled prerequisite puzzles through the model-free checked path using a fresh store."""

import argparse
from contextlib import ExitStack, closing
import json
from pathlib import Path
import statistics
import time

from engine.admission import digest
from engine.evidence_workflow import run
from engine.knowledge import KnowledgeStore


CASES = (
    ("What could block Dispatch in Atlas workshop?", {
        ("atlas workshop", "requires", 1, "dispatch", "inspection"),
        ("atlas workshop", "requires", 2, "dispatch", "badge"),
        ("atlas workshop", "requires", 3, "dispatch", "enrollment"),
        ("atlas workshop", "blocked", 3, "dispatch", "badge"),
    }),
    ("What could block Dispatch in Birch workshop?", {
        ("birch workshop", "requires", 1, "dispatch", "seal"),
        ("birch workshop", "requires", 2, "dispatch", "register"),
    }),
    ("What could block Dispatch?", set()),
    ("What does Release require in Delta studio?", set()),
    ("What could block Intake in Delta studio?", set()),
    ("What does Winding require in Delta studio?", set()),
    ("What are the prerequisites for Pickup in Linden center?", {
        ("linden center", "blocked", 1, "pickup", "ledger"),
    }),
    ("What could block Intake in Linden center?", set()),
    ("What does Upload indirectly require in Linden center?", set()),
    ("What could block Packing in Atlas workshop?", {
        ("atlas workshop", "requires", 1, "packing", "badge"),
        ("atlas workshop", "requires", 2, "packing", "enrollment"),
        ("atlas workshop", "blocked", 2, "packing", "badge"),
    }),
)


def assess(store, result, expected):
    with closing(store.connect()) as db:
        rows = list(db.execute("""
            SELECT d.*, e.depth, s.text, s.status FROM discovery_proofs d
            JOIN exploration e USING (session_id, child) JOIN statements s ON s.id=d.child
            WHERE d.session_id=?
        """, (result["session_id"],)))
        broken = []
        found = set()
        for row in rows:
            chain = json.loads(row["chain"])
            found.add((row["scope"], row["rule"], row["depth"], chain[0], chain[-1]))
            actual = {item["id"]: item for item in db.execute("""
                SELECT x.*, s.path, s.text AS original FROM exploration_evidence l
                JOIN excerpts x ON x.id=l.excerpt_id JOIN sources s ON s.id=x.source_id
                WHERE l.session_id=? AND l.child=?
            """, (row["session_id"], row["child"]))}
            premise_ids = json.loads(row["premise_ids"])
            expected_premises = [f"{a} requires {b}." for a, b in zip(chain, chain[1:])]
            if row["rule"] == "blocked":
                expected_premises.append(f"{chain[-1]} is unavailable.")
            if (row["status"] != "unverified" or set(actual) != set(premise_ids)
                    or [actual[k]["text"].casefold() for k in premise_ids] != expected_premises
                    or any(item["original"][item["start"]:item["end"]] != item["text"] for item in actual.values())):
                broken.append(row["child"])
        inputs = list(db.execute("""
            SELECT s.path, s.id, s.text FROM discovery_inputs i JOIN sources s ON s.id=i.source_id
            WHERE i.session_id=?
        """, (result["session_id"],)))
        invalid_inputs = not inputs or any(digest(row["path"] + "\0" + row["text"]) != row["id"] for row in inputs)
        other_steps = db.execute("""
            SELECT count(*) FROM exploration e LEFT JOIN discovery_proofs d USING (session_id, child)
            LEFT JOIN exploration_contributions c USING (session_id, child)
            WHERE e.session_id=? AND d.child IS NULL AND (c.kind IS NULL OR c.kind<>'test_plan')
        """, (result["session_id"],)).fetchone()[0]
        active_fact_writes = db.execute("""
            SELECT count(*) FROM relations WHERE session_id=? AND status<>'pending_review'
        """, (result["session_id"],)).fetchone()[0]
    return {"found": sorted(found), "missing": sorted(expected - found), "unexpected": sorted(found - expected),
            "broken_proofs": broken, "unchecked_cascade_claims": other_steps,
            "active_fact_writes": active_fact_writes, "invalid_inputs": int(invalid_inputs)}


class CheckedProbe:
    identity = "checked-benchmark"

    def generate(self, *_):
        raise AssertionError("A checked query unexpectedly called a model")

    def __call__(self, _memory):
        raise AssertionError("A checked query unexpectedly loaded the hybrid runtime")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=int, choices=range(1, len(CASES) + 1), default=len(CASES))
    parser.add_argument("--passes", type=int, choices=range(2, 21), default=5)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if output == root / "storage" or root / "storage" in output.parents:
        parser.error("Use a new directory outside the live storage tree")
    output.mkdir(parents=True, exist_ok=False)
    library = root / "research" / "fixtures" / "discovery"
    store = KnowledgeStore(output / "store")
    records = []
    with ExitStack() as stack:
        worker = CheckedProbe()
        out = stack.enter_context((output / "runs.jsonl").open("x", encoding="utf-8"))
        for pass_number in range(1, args.passes + 1):
            for query, expected in CASES[:args.cases]:
                start = time.monotonic()
                result = run(store, worker, query, library=library, depth=3, hybrid=worker)
                scoring = assess(store, result, expected if pass_number == 1 else set())
                scoring["rechecked"] = sum(row["reused"] for row in result.get("checked_discoveries", []))
                scoring["recheck_errors"] = abs(scoring["rechecked"] - (len(expected) if pass_number > 1 else 0))
                answer_status = "source_relative_hypothesis" if expected else "insufficient"
                scoring["reader_answer_errors"] = int(result.get("answer_status") != answer_status
                                                       or bool(result.get("citations")))
                row = {"query": query, "pass": pass_number, "seconds": time.monotonic() - start,
                       "scoring": scoring, "result": result}
                records.append(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                print(f"{len(records):03d}/{args.passes * args.cases} {row['seconds']:5.3f}s "
                      f"{len(scoring['found'])} discoveries | {query}", flush=True)
    summary = {"sessions": len(records), "passes": args.passes, "model_calls": 0,
               "expected_first_pass": sum(len(expected) for _, expected in CASES[:args.cases]),
               "first_pass_discoveries": sum(len(row["scoring"]["found"]) for row in records if row["pass"] == 1),
               "repeat_discoveries": sum(len(row["scoring"]["found"]) for row in records if row["pass"] > 1),
               "median_seconds": round(statistics.median(row["seconds"] for row in records), 4),
               "max_depth": max((hit[2] for row in records for hit in row["scoring"]["found"]), default=0),
               "proposed_tests": sum(len(row["result"].get("proposed_test_ids", [])) for row in records)}
    for metric in ("missing", "unexpected", "broken_proofs", "unchecked_cascade_claims", "active_fact_writes",
                   "rechecked", "recheck_errors", "reader_answer_errors", "invalid_inputs"):
        summary[metric] = sum(len(value) if isinstance(value, list) else value
                              for row in records for value in (row["scoring"][metric],))
    summary["uncommitted"] = sum(not row["result"]["committed"] for row in records)
    with closing(store.connect()) as db:
        summary["database_integrity"] = db.execute("PRAGMA quick_check").fetchone()[0]
        summary["foreign_key_errors"] = len(db.execute("PRAGMA foreign_key_check").fetchall())
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if any(summary[k] for k in ("missing", "unexpected", "broken_proofs", "unchecked_cascade_claims",
                                "active_fact_writes", "uncommitted", "recheck_errors", "reader_answer_errors",
                                "foreign_key_errors", "invalid_inputs")) or (
            summary["database_integrity"] != "ok"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
