"""Export an interactive, single-file dashboard from a local PDF replay."""

import argparse
import csv
import json
from pathlib import Path

from engine.knowledge import atomic_write
from research.science_pdf_replay import read_progress


def build(run):
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    rows = read_progress(run / "questions.jsonl")
    explored = {row["number"]: row for row in read_progress(run / "exploration.jsonl")}
    reviews = {}
    spotchecks = Path(__file__).with_name("science_pdf_spotcheck.tsv")
    if manifest.get("target") == 100 and run.name == "science-pdf-100" and spotchecks.is_file():
        with spotchecks.open(encoding="utf-8", newline="") as file:
            reviews = {int(number): {"verdict": verdict, "note": note}
                       for number, verdict, note in csv.reader(file, delimiter="\t")}
    for row in rows:
        row["spotcheck"] = reviews.get(row["number"])
        for citation in row["citations"]:
            citation.pop("path", None)
            citation.pop("source_id", None)
        row.pop("report_path", None)
        deep = explored.get(row["number"])
        if deep:
            result = deep["result"]
            steps = result.get("cascade", {}).get("stages", [])
            row["exploration"] = {"depth": result.get("cascade", {}).get("reached_depth", 0),
                                  "seconds": deep["seconds"], "hypotheses": result.get("checked_discoveries", []),
                                  "other_hypotheses": max(0, len(result.get("hypothesis_ids", [])) -
                                                          len(result.get("checked_discovery_ids", []))),
                                  "test_plans": len(result.get("proposed_test_ids", [])),
                                  "drafts": sum(len(step.get("candidates", [])) for step in steps),
                                  "decisions": [item.get("decision") for step in steps for item in step.get("candidates", [])]}
    payload = json.dumps({"meta": manifest, "rows": rows}, ensure_ascii=True).replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    path = run / "dashboard.html"
    atomic_write(path, template.replace("/*__RUN_DATA__*/null", payload))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(build(parser.parse_args().run))
