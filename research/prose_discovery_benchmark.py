"""Replay labelled ordinary-prose discovery cases through the real offline hybrid."""

import argparse
from contextlib import ExitStack, closing
import json
from pathlib import Path
from statistics import median
from time import monotonic

from engine.admission import digest
from engine.bounded_inference import Qwen4Worker, gpu_slot
from engine.evidence_workflow import run
from engine.hybrid_runtime import HybridRuntime
from engine.knowledge import KnowledgeStore


CASES = (
    ("What could block bench release in telescope manual?", "telescope manual", "bench release",
     {("requires", 1, "calibration card"), ("requires", 2, "reference board"),
      ("requires", 3, "marker kit"), ("blocked", 2, "calibration card")}),
    ("What does kiln intake depend on in pottery workshop?", "pottery workshop", "kiln intake",
     {("requires", 1, "batch ticket"), ("requires", 2, "tray label")}),
    ("What could block bench release in fleet notes?", "fleet notes", "bench release",
     {("requires", 1, "loading strap")}),
    ("What does cart staging require?", "old annex", "cart staging", {("requires", 1, "floor marker")}),
    ("What could block rack intake?", "relay handbook", "rack intake", {("requires", 1, "clamp")}),
    ("What could block press release?", "paper mill", "press release",
     {("requires", 1, "paper gauge"), ("requires", 2, "index strip"), ("requires", 3, "dye panel"),
      ("blocked", 3, "index strip")}),
    ("What does pulp start depend on?", "paper mill", "pulp start",
     {("requires", 1, "mesh tray"), ("blocked", 2, "mesh tray")}),
    ("What does spindle release require?", "textile floor", "spindle release", {("requires", 1, "spool insert")}),
    *((q, "", "", set()) for q in (
        "What blocks bench release?", "What blocks field release?", "What blocks launch release?",
        "What does parcel intake require?", "What does frame release require?", "What blocks lamp release?",
        "What does loom intake need?", "What would block press release if the index strip is available?",
        "What could block bench release in telescope manual annex?",
    )),
)
HOLDOUT = (
    ("What could block packet dispatch?", "seed library", "packet dispatch",
     {("requires", 1, "ledger entry"), ("requires", 2, "shelf code"), ("requires", 3, "drawer map"),
      ("blocked", 2, "ledger entry")}),
    ("What does catalog intake require?", "seed library", "catalog intake", {("requires", 1, "accession stamp")}),
    ("What could block rack staging?", "ceramics studio", "rack staging",
     {("requires", 1, "shelf insert"), ("blocked", 2, "shelf insert")}),
    ("What does frame staging depend on?", "bicycle workshop", "frame staging", {("requires", 1, "guide card")}),
    *((q, "", "", set()) for q in (
        "What could block tray drying?", "What does paper intake require?", "What does glass intake depend on?",
        "What does wheel release require?", "What about the prerequisite for rack staging yesterday?",
    )),
)


def audit(store, result, scope, subject, expected):
    with closing(store.connect()) as db:
        rows = list(db.execute("""
            SELECT d.*,e.depth,s.status FROM discovery_proofs d JOIN exploration e USING(session_id,child)
            JOIN statements s ON s.id=d.child WHERE d.session_id=?
        """, (result["session_id"],)))
        broken = []
        found = set()
        for row in rows:
            chain = json.loads(row["chain"])
            found.add((row["scope"], chain[0], row["rule"], row["depth"], chain[-1]))
            actual = db.execute("""
                SELECT x.*,s.path,s.text AS original FROM exploration_evidence l
                JOIN excerpts x ON x.id=l.excerpt_id JOIN sources s ON s.id=x.source_id
                JOIN discovery_inputs i ON i.source_id=s.id AND i.session_id=l.session_id
                WHERE l.session_id=? AND l.child=?
            """, (row["session_id"], row["child"])).fetchall()
            if (row["status"] != "unverified" or len({item["source_id"] for item in actual}) != 1
                    or {item["id"] for item in actual} != set(json.loads(row["premise_ids"]))
                    or any(item["original"][item["start"]:item["end"]] != item["text"] or
                           digest(item["path"] + "\0" + item["original"]) != item["source_id"] for item in actual)):
                broken.append(row["child"])
        unsafe = db.execute("""
            SELECT count(*) FROM exploration e LEFT JOIN discovery_proofs d USING(session_id,child)
            LEFT JOIN exploration_contributions c USING(session_id,child)
            WHERE e.session_id=? AND d.child IS NULL AND (c.kind IS NULL OR c.kind<>'test_plan')
        """, (result["session_id"],)).fetchone()[0]
    wanted = {(scope, subject, *item) for item in expected}
    return {"found": sorted(found), "missing": sorted(wanted - found), "unexpected": sorted(found - wanted),
            "broken_proofs": broken, "unchecked_cascade_claims": unsafe}


class ProofOnlyReplay:
    identity = "quote-selector-abstains"

    def generate(self, messages, schema, budget):
        if budget == 64:
            return '{"ids":[]}', {}
        return '{"question":"","action":"","observation":""}' if budget == 175 else '{}', {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--passes", type=int, choices=range(2, 5), default=2)
    parser.add_argument("--scouts", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--suite", choices=["main", "holdout"], default="main")
    parser.add_argument("--limit", type=int, help="Replay only the first N cases")
    parser.add_argument("--proof-only", action="store_true", help="Run the real admission and store without starting inference")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if output == root / "storage" or root / "storage" in output.parents:
        parser.error("Use a new directory outside the live storage tree")
    output.mkdir(parents=True, exist_ok=False)
    store = KnowledgeStore(output / "store")
    cases, library = ((CASES, root / "research/fixtures/prose_discovery") if args.suite == "main" else
                      (HOLDOUT, root / "research/fixtures/prose_discovery_holdout"))
    if args.limit is not None:
        if not 1 <= args.limit <= len(cases):
            parser.error(f"--limit must be between 1 and {len(cases)}")
        cases = cases[:args.limit]
    records = []
    with ExitStack() as stack:
        if args.proof_only:
            from types import SimpleNamespace
            from unittest.mock import patch

            worker = ProofOnlyReplay()
            worker.slots = args.scouts
            reviewer = SimpleNamespace(identity="proof-only reviewer")
            stack.enter_context(patch("engine.hybrid_exploration.explore_hybrid", side_effect=lambda *_a, **_kw: ([], [])))

            def hybrid(memory):
                return worker, SimpleNamespace(encoder=reviewer, judge=reviewer, contributions=True,
                                               context=lambda *_a, **_kw: [])
        else:
            stack.enter_context(gpu_slot())
            worker = stack.enter_context(Qwen4Worker().running())
            hybrid = HybridRuntime(stack, args.scouts)
        out = stack.enter_context((output / "runs.jsonl").open("x", encoding="utf-8"))
        for p in range(1, args.passes + 1):
            for query, scope, subject, expected in cases:
                start = monotonic()
                result = run(store, worker, query, library=library, hybrid=hybrid, depth=3)
                scoring = audit(store, result, scope, subject, expected if p == 1 else set())
                seen = {(row["rule"], row["depth"], row["chain"][-1]) for row in result.get("checked_discoveries", [])}
                scoring["display_error"] = int(seen != expected)
                scoring["rechecked"] = sum(row["reused"] for row in result.get("checked_discoveries", []))
                scoring["repeat_error"] = int(scoring["rechecked"] != (len(expected) if p > 1 else 0))
                scoring["wrong_scope_citations"] = sum(
                    scope != Path(cite["path"]).stem.replace("-", " ").replace("_", " ")
                    for cite in result.get("citations", []) if scope
                )
                scoring["missing_reader_hypotheses"] = sum(
                    item["text"] not in result["answer"] for item in result.get("checked_discoveries", [])
                )
                row = {"query": query, "pass": p, "seconds": monotonic() - start, "scoring": scoring, "result": result}
                records.append(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                print(f"{len(records):02d}/{len(cases) * args.passes} {row['seconds']:5.1f}s "
                      f"{len(scoring['found'])} new | {query}", flush=True)
    summary = {"sessions": len(records), "scouts": args.scouts, "passes": args.passes, "proof_only": args.proof_only,
               "expected_first_pass": sum(len(expected) for _, _, _, expected in cases),
               "first_pass_discoveries": sum(len(row["scoring"]["found"]) for row in records if row["pass"] == 1),
               "repeat_discoveries": sum(len(row["scoring"]["found"]) for row in records if row["pass"] > 1),
               "median_seconds": round(median(row["seconds"] for row in records), 2),
               "max_depth": max((row["depth"] for item in records
                                 for row in item["result"].get("checked_discoveries", [])), default=0)}
    for metric in ("missing", "unexpected", "broken_proofs", "unchecked_cascade_claims",
                   "rechecked", "display_error", "repeat_error", "wrong_scope_citations", "missing_reader_hypotheses"):
        summary[metric] = sum(len(v) if isinstance(v, list) else v for row in records for v in (row["scoring"][metric],))
    with closing(store.connect()) as db:
        summary["database_integrity"] = db.execute("PRAGMA quick_check").fetchone()[0]
        summary["foreign_key_errors"] = len(db.execute("PRAGMA foreign_key_check").fetchall())
    summary["uncommitted"] = sum(not row["result"]["committed"] for row in records)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if any(summary[k] for k in ("missing", "unexpected", "broken_proofs", "unchecked_cascade_claims", "display_error",
                                "repeat_error", "wrong_scope_citations", "missing_reader_hypotheses",
                                "foreign_key_errors", "uncommitted")) or summary["database_integrity"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
