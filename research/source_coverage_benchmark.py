"""Score exact quote coverage on a separate local document with fixed expectations."""

import argparse
import json
from pathlib import Path

from engine.bounded_inference import Qwen4Worker, gpu_slot
from engine.evidence_workflow import run
from engine.knowledge import KnowledgeStore


SOURCE = Path(__file__).parent / "fixtures/coverage/workshop.txt"
# Expectations are source-relative, not a claim about events beyond the fixture.
CASES = (
    ("What are the functions of the feed pump and the pressure relief valve?", "source_quote",
     ("moves cooling water through the jacket", "vents trapped air")),
    ("What is the function of the feed pump, and what is the purpose of the return gauge?", "source_quote",
     ("moves cooling water through the jacket", "displays the pressure at the outlet")),
    ("What are the functions of the feed pump and the optical spectrometer?", "partial_source_quote",
     ("moves cooling water through the jacket",)),
    ("Did the generator run on Friday?", "source_limit", ("no generator execution logs for Friday",)),
    ("Did the pressure test complete on Tuesday?", "source_quote", ("completed on Tuesday at 14:15",)),
    ("Was the generator scheduled to run on Friday?", "source_quote", ("scheduled to run on Friday",)),
    ("Did the humidity probe have documented calibration?", "source_limit", ("no calibration records for the humidity probe",)),
    ("Did the telescope capture an asteroid?", "insufficient", ()),
    ("Did the intake sensor's alarm thresholds change when it was replaced?", "source_quote", ("alarm thresholds did not change",)),
)


def quality(query, expected, needles, result):
    quotes = [item["quote"] for item in result.get("citations", ())]
    return {"query": query, "expected": expected, "actual": result["answer_status"], "quotes": quotes,
            "passed": expected == result["answer_status"] and all(any(needle in quote for quote in quotes) for needle in needles)
                      and (bool(needles) or not quotes)}


def unused(_):
    raise AssertionError("Root-only benchmark unexpectedly loaded cascade assets")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    with gpu_slot(), Qwen4Worker().running() as worker, (args.output / "cases.jsonl").open("x", encoding="utf-8") as out:
        stores = {name: KnowledgeStore(args.output / name) for name in ("plain", "coverage")}
        for query, expected, needles in CASES:
            row = {name: quality(query, expected, needles, run(store, worker, query, source_paths=[SOURCE],
                        hybrid=unused if name == "coverage" else None)) for name, store in stores.items()}
            results.append(row)
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"{row['plain']['passed']!s:5} {row['coverage']['passed']!s:5} {query}", flush=True)
        counts = {name: sum(row[name]["passed"] for row in results) for name in stores}
        print(json.dumps({"matched": counts, "cases": len(results)}), flush=True)


if __name__ == "__main__":
    main()
