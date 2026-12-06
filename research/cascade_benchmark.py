"""Replay the same queries in an isolated store with a single resident worker."""

import argparse
from contextlib import ExitStack, closing
import json
from pathlib import Path
import statistics
import subprocess
from threading import Event, Thread
import time

from engine.bounded_inference import Qwen4Worker, gpu_slot
from engine.evidence_workflow import run
from engine.expansion_limits import MAX_SCOUT_SLOTS, MAX_STRESS_DEPTH, StressLimits
from engine.knowledge import KnowledgeStore


def sample_gpu(stop, values):
    while not stop.is_set():
        try:
            result = subprocess.check_output(
                ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True, timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            values.append(int(result.strip()))
        except (OSError, ValueError, subprocess.SubprocessError):
            return
        stop.wait(1)


QUERIES = (
    "How do large language models generate text?",
    "How do large language models generate text?",
    "How does a language model produce its next token?",
    "How can a language model use retrieved passages?",
    "How can we check whether a retrieved passage supports a claim?",
    "What is the difference between quoting a text and verifying a claim?",
    "How does a retrieval index find documents?",
    "What causes a retrieval index to miss relevant documents?",
    "How can we test whether retrieval has missed relevant evidence?",
    "What is the difference between precision and recall in retrieval?",
    "Which mineral occurs most often on the surface of Venus?",
    "How do large language models generate text?",
)

HOLDOUT_QUERIES = (
    "How are search precision and recall calculated in this evaluation?",
    "How are search precision and recall calculated in this evaluation?",
    "Which denominator does recall use in the search evaluation?",
    "Is a report of equipment damage the same as verification of damage?",
    "When does the backup run under the current policy?",
    "Did the backup run on Sunday under the current policy?",
    "What happens to sensor alerts above 40 degrees?",
    "What happens below 40 degrees for sensor alerts?",
    "What caused the orchard yield to change?",
    "What were the roles of the retrieval index and the exact source quotation?",
    "How should the search evaluation handle a report that cited the right document for the wrong claim?",
    "How are search precision and recall calculated in this evaluation?",
)

STRESS_QUERIES = HOLDOUT_QUERIES + (
    "How could we tell whether the reported equipment damage happened before the postponed inspection?",
    "What records could distinguish an unscheduled backup from a missing execution log?",
    "How could the orchard study separate rainfall and fertilizer effects?",
    "How would we test both boundaries of the garden sensor alert policy?",
    "When might two independent search systems disagree on recall even if their precision matches?",
    "How do measurement errors change the interpretation of a search evaluation?",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New scratch directory")
    parser.add_argument("--library", type=Path, default=Path("tests/fixtures"))
    parser.add_argument("--suite", choices=("repeat", "holdout", "stress"), default="repeat")
    parser.add_argument("--count", type=int, help="Number of questions from the selected suite per pass")
    parser.add_argument("--passes", type=int, choices=range(1, 5), default=1, help="Repeat the suite against the same scratch store")
    parser.add_argument("--scouts", type=int, choices=range(1, MAX_SCOUT_SLOTS + 1), help="Enable the hybrid with this many CPU slots")
    parser.add_argument("--legacy-curator", action="store_true", help="Comparison only: use the older candidate admission checks")
    parser.add_argument("--depth", type=int, choices=range(1, MAX_STRESS_DEPTH + 1), default=3)
    parser.add_argument("--stress", action="store_true", help="Enable stall retries and extended limits")
    parser.add_argument("--seconds-per-query", type=int, default=480)
    parser.add_argument("--stall-retries", type=int, default=1)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--sample-vram", action="store_true", help="Sample total GPU memory once per second")
    args = parser.parse_args()
    if args.stress and not args.scouts:
        parser.error("--stress requires --scouts")
    if not args.stress and (args.depth > 3 or (args.scouts or 0) > 4):
        parser.error("More than three steps or four scouts requires --stress")
    try:
        stress = StressLimits(args.seconds_per_query, args.stall_retries, args.width) if args.stress else None
    except ValueError as error:
        parser.error(str(error))
    suite = {"repeat": QUERIES, "holdout": HOLDOUT_QUERIES, "stress": STRESS_QUERIES}[args.suite]
    count = len(suite) if args.count is None else args.count
    if not 1 <= count <= len(suite):
        parser.error(f"--count must be between 1 and {len(suite)} for this suite")
    questions = suite[:count] * args.passes
    # Refuse reuse so repeated benchmark runs cannot contaminate the comparison.
    output = args.output.resolve()
    live = (Path(__file__).resolve().parents[1] / "storage").resolve()
    if output == live or live in output.parents:
        parser.error("The benchmark output must be outside the live storage tree")
    output.mkdir(parents=True, exist_ok=False)
    store = KnowledgeStore(args.output / "store", extended=args.stress)
    rows, memory_samples = [], []
    with ExitStack() as stack:
        stack.enter_context(gpu_slot())
        if args.sample_vram:
            stop = Event()
            monitor = Thread(target=sample_gpu, args=(stop, memory_samples), daemon=True)
            monitor.start()
            stack.callback(monitor.join, 6)
            stack.callback(stop.set)
        worker = stack.enter_context(Qwen4Worker().running())
        out = stack.enter_context((args.output / "runs.jsonl").open("x", encoding="utf-8"))
        hybrid = None
        if args.scouts:
            from engine.hybrid_runtime import HybridRuntime

            hybrid = HybridRuntime(stack, args.scouts, contributions=not args.legacy_curator)
        for query in questions:
            started = time.monotonic()
            result = run(store, worker, query, library=args.library, depth=args.depth, hybrid=hybrid, stress=stress)
            with closing(store.connect()) as db:
                record = db.execute("SELECT count(*), count(DISTINCT question) FROM exploration").fetchone()
                hypotheses = [dict(row) for row in db.execute(
                    """SELECT e.depth, e.question, c.text, p.text AS parent, v.kind AS contribution_kind, v.delta, v.observable_check
                       FROM exploration e JOIN statements c ON c.id=e.child
                       LEFT JOIN statements p ON p.id=e.parent LEFT JOIN exploration_contributions v
                       ON e.session_id=v.session_id AND e.child=v.child WHERE e.session_id=? ORDER BY e.depth, e.rowid""",
                    (result["session_id"],),
                )]
                leads = [dict(row) for row in db.execute(
                    """SELECT e.question, c.text AS claim, x.text AS quote, a.judgment, a.score
                       FROM exploration_evidence l JOIN exploration e ON e.session_id=l.session_id AND e.child=l.child
                       JOIN statements c ON c.id=l.child JOIN excerpts x ON x.id=l.excerpt_id
                       LEFT JOIN exploration_assessments a ON a.session_id=l.session_id AND a.child=l.child
                            AND a.excerpt_id=l.excerpt_id WHERE l.session_id=?""",
                    (result["session_id"],),
                )]
            row = {"query": query, "seconds": round(time.monotonic() - started, 3), "result": result,
                   "hypotheses": hypotheses, "exploration_rows": record[0], "distinct_questions": record[1]}
            row["evidence_leads"] = leads
            rows.append(row)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{len(rows):02d}/{len(questions)} {row['seconds']:6.1f}s depth {result.get('cascade', {}).get('reached_depth', 0)} "
                  f"{result['status']} {len(hypotheses)} additions | {query}", flush=True)
    stages = [stage for row in rows for stage in row["result"].get("cascade", {}).get("stages", [])]
    candidates = [candidate for stage in stages for candidate in stage.get("candidates", [])]
    summary = {"sessions": len(rows), "median_seconds": statistics.median(row["seconds"] for row in rows),
               "total_query_seconds": round(sum(row["seconds"] for row in rows), 3),
               "requested_depth": args.depth, "scouts": args.scouts, "passes": args.passes,
               "max_reached_depth": max((item["depth"] for row in rows for item in row["hypotheses"]), default=0),
               "generation_attempts": sum(stage.get("generation_slots", 0) for stage in stages),
               "stalled_level_retries": sum(stage.get("attempt", 1) > 1 and "generation_slots" in stage for stage in stages),
               "hypotheses": sum(item["contribution_kind"] != "test_plan" for row in rows for item in row["hypotheses"]),
               "proposed_tests": sum(item["contribution_kind"] == "test_plan" for row in rows for item in row["hypotheses"]),
               "distinct_questions": rows[-1]["distinct_questions"],
               "decisions": {decision: sum(candidate["decision"] == decision for candidate in candidates)
                             for decision in sorted({candidate["decision"] for candidate in candidates})},
               "reused_candidates": sum(candidate["decision"] == "reused" for candidate in candidates),
               "evidence_leads": sum(len(row["evidence_leads"]) for row in rows),
               "peak_in_flight": max((stage.get("peak_in_flight", 1) for stage in stages), default=0),
               "sampled_peak_gpu_mib": max(memory_samples, default=None), "gpu_samples": len(memory_samples)}
    with (args.output / "summary.json").open("x", encoding="utf-8") as out:
        json.dump(summary, out, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
