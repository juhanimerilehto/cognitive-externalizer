"""Replay fixed useful/weak examples and the actual audited stress candidates."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from engine.admission import read_library, retrieve
from engine.bounded_inference import Qwen4Worker, gpu_slot
from engine.contribution import ACTION, admissible, arithmetic, assess, assess_plan
from research.cascade_quality import IDEAS
from research.stress_audit import REVIEWED_SHA256, review_material
from research.stress_report import read_runs


PLAN_CHECKS = {
    0: "Measure the difference in recall for the paired synonym queries.",
    2: "A matching dated completion entry records completion for the specific job.",
    8: "Compare yield across water treatments at the fixed fertilizer level.",
    10: "Record whether an alert fires at the boundary and just above it.",
    14: "Record the difference in token counts across the matched strings.",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress", type=Path, default=Path(".model-eval/stress-9x8-20261205/runs.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.stress.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != REVIEWED_SHA256:
            parser.error("The audit labels apply only to the reviewed stress replay")
    samples, _ = review_material(read_runs(args.stress))
    sources = read_library(Path("research/fixtures/hybrid"))
    cases = [("fixed", "useful" if useful else "weak", root, parent, question, claim)
             for useful, root, parent, question, claim in IDEAS]
    cases += [("audit", item["label"], item["root"], item["parent"] or item["root"], item["question"], item["text"])
              for group in samples for item in group["reviewed"]]
    counts = Counter()
    with gpu_slot(), Qwen4Worker().running() as worker, args.output.open("x", encoding="utf-8") as out:
        for i, (suite, expected, root, parent, question, claim) in enumerate(cases):
            passages = [hit.text for hit in retrieve(root, sources, limit=3, context=True)] if suite == "audit" else []
            notes = [{"n": 1, "claim": parent, "status": "unverified"}]
            if suite == "fixed" and i in PLAN_CHECKS and ACTION.search(claim):
                result = assess_plan(worker, root, question, claim, PLAN_CHECKS[i], notes, passages)
            else:
                result = None if arithmetic(claim) == "incorrect" else assess(worker, root, parent, question, claim, notes, passages)
            accepted = result is not None and result.verdict == "add" and not admissible(claim, result)
            promoted = bool(accepted and result.kind == "test_plan")
            counts[(suite, expected, bool(accepted))] += 1
            out.write(json.dumps({"suite": suite, "expected": expected, "accepted": bool(accepted), "claim": claim,
                                  "eligible_as_plan": promoted,
                                  "review": result.model_dump() if result else None}, ensure_ascii=False) + "\n")
    print(json.dumps({f"{suite}:{expected}:{accepted}": n for (suite, expected, accepted), n in counts.items()}, indent=2))


if __name__ == "__main__":
    main()
