"""Replay a fresh prose holdout with actual offline workers and quote-level scoring."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import median
from time import monotonic

from engine.bounded_inference import Qwen4Worker, gpu_slot
from engine.evidence_workflow import run
from engine.hybrid_runtime import HybridRuntime
from engine.knowledge import KnowledgeStore
from research.stress_report import database_checks


CASES = (
    ("When does the continuity sweep run under the current relay policy?",
     ("schedules a continuity sweep on Tuesdays at 09:30",), ("under the prior policy",)),
    ("Did a continuity sweep take place on Saturday under the current relay policy?",
     ("no execution records after September 14",), ("completed on September 12", "schedules a continuity sweep")),
    ("What readings trigger vibration warnings above 18?",
     ("strictly above 18 millimeters per second",), ()),
    ("What triggers the quiet-state notice in the vibration controller?",
     ("strictly below 2 millimeters per second",), ()),
    ("Do the exact vibration readings of 18 and 2 trigger either notice?",
     ("Readings at 18 and 2 do not trigger either notice",), ()),
    ("What caused the cabinet noise reduction?",
     ("did not establish the cause of the noise reduction",), ()),
    ("What are the roles of the catalog key and the shelf map?",
     ("identifies a single entry", "locates the physical drawer"), ()),
    ("Was the reported cracked tray independently verified?",
     ("reported crack was not independently verified",), ()),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scouts", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--passes", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if output == root / "storage" or root / "storage" in output.parents:
        parser.error("Use a new directory outside the live storage tree")
    output.mkdir(parents=True, exist_ok=False)
    library = root / "research/fixtures/discovery_prose"
    store = KnowledgeStore(output / "store")
    records = []
    with ExitStack() as stack:
        stack.enter_context(gpu_slot())
        worker = stack.enter_context(Qwen4Worker().running())
        hybrid = HybridRuntime(stack, args.scouts)
        out = stack.enter_context((output / "runs.jsonl").open("x", encoding="utf-8"))
        for pass_number in range(1, args.passes + 1):
            for query, required, prohibited in CASES:
                start = monotonic()
                result = run(store, worker, query, library=library, depth=3, hybrid=hybrid)
                quotes = [item["quote"] for item in result.get("citations", [])]
                missing = [part for part in required if not any(part in quote for quote in quotes)]
                wrong = [part for part in prohibited if any(part in quote for quote in quotes)]
                row = {"pass": pass_number, "query": query, "seconds": monotonic() - start, "missing": missing,
                       "wrong_scope": wrong, "result": result}
                records.append(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                print(f"{len(records):02d}/{args.passes * len(CASES)} {row['seconds']:5.1f}s "
                      f"{'MISS' if missing or wrong else 'PASS'} | {query}", flush=True)
    summary = {"sessions": len(records), "scout_slots": args.scouts, "passes": args.passes,
               "citation_passes": [sum(not (row["missing"] or row["wrong_scope"])
                                      for row in records if row["pass"] == i) for i in range(1, args.passes + 1)],
               "wrong_scope_quotes": sum(len(row["wrong_scope"]) for row in records),
               "median_seconds": round(median(row["seconds"] for row in records), 2),
               "proposed_tests": [sum(len(row["result"].get("proposed_test_ids", []))
                                      for row in records if row["pass"] == i) for i in range(1, args.passes + 1)],
               "unsupported_cascade_hypotheses": sum(len(row["result"].get("hypothesis_ids", [])) for row in records),
               "database": database_checks(store.path)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if (summary["citation_passes"] != [len(CASES)] * args.passes or summary["wrong_scope_quotes"]
            or summary["unsupported_cascade_hypotheses"]
            or summary["database"] != {"integrity": "ok", "foreign_key_errors": 0, "offset_errors": 0, "lineage_errors": 0}):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
