"""Run the real checked discovery and SQLite projection without loading a model."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.evidence_workflow import run
from engine.knowledge import KnowledgeStore


class NoModel:
    identity = "checked-demo"

    def generate(self, *_):
        raise RuntimeError("The deterministic demo must not start a model.")


def no_hybrid(_):
    raise RuntimeError("The deterministic demo must not start hybrid workers.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=ROOT / ".demo-store")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = run(KnowledgeStore(args.store), NoModel(), "What could block Night release in Observatory?",
                 source_paths=[ROOT / "demo/observatory.md"], hybrid=no_hybrid, depth=3)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(result["answer"])
        print(f"\nNew hypotheses: {len(result['checked_discovery_ids'])}")
        print(f"Session report: {result.get('session_markdown_path', 'projection pending')}")
    if not result["committed"] or result["projection_pending"] or len(result["checked_discoveries"]) != 4:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
