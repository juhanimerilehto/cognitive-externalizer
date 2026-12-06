from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.expansion_limits import MAX_SCOUT_SLOTS, MAX_STRESS_DEPTH, StressLimits


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Cognitive Externalizer CLI")
    parser.add_argument("query", nargs="?", help="User query to process")
    parser.add_argument("--mode", type=int, choices=[1, 2, 3], default=1, help="Query mode")
    parser.add_argument("--topic", default=None, help="Optional markdown topic override")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k graph nodes for mode 3 researcher queries")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    parser.add_argument("--source", type=Path, action="append", default=[], help="Local UTF-8 evidence file (repeatable)")
    parser.add_argument("--library", type=Path, default=PROJECT_ROOT / "storage/sources",
                        help="Directory of local UTF-8 .txt and .md sources")
    parser.add_argument("--depth", type=int, choices=range(MAX_STRESS_DEPTH + 1), help="Maximum exploration steps (default: 3; stress: 8)")
    parser.add_argument("--critical", action="store_true", help="Hold an irreversible or life-critical decision for human review")
    parser.add_argument("--profile", choices=["qwen2", "qwen4-pilot", "hybrid-pilot"], default="qwen2")
    parser.add_argument("--scouts", type=int, choices=range(1, MAX_SCOUT_SLOTS + 1), help="Hybrid CPU scout slots (default: 1; stress: 9)")
    parser.add_argument("--stress", action="store_true", help="Enable wider/deeper hybrid exploration in a separate store")
    parser.add_argument("--store", type=Path, help="Override the evidence-store directory (for isolated runs)")
    parser.add_argument("--rebuild-markdown", action="store_true", help="Rebuild Markdown from the evidence store")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if not args.rebuild_markdown and (not args.query or not args.query.strip()):
        parser.error("query is required unless rebuilding Markdown")
    if not 1 <= args.top_k <= 100:
        parser.error("--top-k must be between 1 and 100")
    if (args.source or args.critical) and (args.mode == 3 or args.rebuild_markdown):
        parser.error("--source and --critical only apply to inference")
    if args.scouts is not None and args.profile != "hybrid-pilot":
        parser.error("--scouts requires --profile hybrid-pilot")
    if args.stress and args.profile != "hybrid-pilot":
        parser.error("--stress requires --profile hybrid-pilot")
    if not args.stress and ((args.depth or 0) > 3 or (args.scouts or 0) > 4):
        parser.error("More than three steps or four scouts requires --stress")
    depth = args.depth if args.depth is not None else (MAX_STRESS_DEPTH if args.stress else 3)
    from engine.admission import local_path
    from engine.knowledge import KnowledgeStore

    stores = {"qwen2": "evidence", "qwen4-pilot": "pilot-qwen4", "hybrid-pilot": "pilot-hybrid"}
    default_store = PROJECT_ROOT / "storage" / ("pilot-hybrid-stress" if args.stress else stores[args.profile])
    try:
        store_path = local_path(local_path(args.store or default_store).resolve())
        if args.profile != "qwen2" and any(store_path == (PROJECT_ROOT / "storage" / name).resolve()
                                         for profile, name in stores.items() if profile != args.profile):
            parser.error("The pilot must use a separate store")
        if args.stress and store_path == (PROJECT_ROOT / "storage/pilot-hybrid").resolve():
            parser.error("Stress runs must use a separate store")
        store = KnowledgeStore(store_path, extended=args.stress)
        if args.rebuild_markdown:
            result = {"status": "complete", "sessions_projected": store.rebuild()}
        elif args.mode == 3:
            result = store.search(args.query, args.top_k)
        else:
            from engine.bounded_inference import Qwen4Worker, TransformersWorker, gpu_slot
            from engine.evidence_workflow import run

            with ExitStack() as stack:
                class LazyWorker:
                    identity = Qwen4Worker.identity if args.profile != "qwen2" else "qwen2-local"
                    validation_retries = 1 if args.profile == "qwen2" else 0
                    cascade_width = 1 if args.profile == "qwen2" else 2
                    worker = None

                    def generate(self, *inputs):
                        if self.worker is None:
                            stack.enter_context(gpu_slot())
                            print(f"Starting local inference ({args.profile})...", file=sys.stderr, flush=True)
                            if args.profile != "qwen2":
                                self.worker = stack.enter_context(Qwen4Worker().running())
                            else:
                                self.worker = TransformersWorker()
                                stack.callback(setattr, self, "worker", None)
                            self.identity = self.worker.identity
                        return self.worker.generate(*inputs)

                hybrid = None
                if args.profile == "hybrid-pilot":
                    from engine.hybrid_runtime import HybridRuntime

                    runtime = HybridRuntime(stack, args.scouts or (MAX_SCOUT_SLOTS if args.stress else 1))

                    def hybrid(memory):
                        print(f"Starting local encoder, judge, and {runtime.slots} CPU scout slot(s)...",
                              file=sys.stderr, flush=True)
                        return runtime(memory)
                result = run(store, LazyWorker(), args.query, args.topic, args.source,
                             depth=depth, library=args.library, critical=args.critical, hybrid=hybrid,
                             stress=StressLimits() if args.stress else None)
    except Exception as error:
        if args.json:
            print(json.dumps({"status": "failed", "error": str(error)}))
        else:
            print(f"Failed: {error}", file=sys.stderr)
        raise SystemExit(1) from None
    result["mode"] = args.mode
    if args.json or "report" not in result:
        print(json.dumps(result, indent=2))
    else:
        print(result["report"])
        if result.get("markdown_path"):
            print(f"Markdown: {result['markdown_path']}")
        if result["projection_pending"]:
            print("Knowledge committed; Markdown rebuild is pending.", file=sys.stderr)
    if result.get("status") == "rejected":
        raise SystemExit(1)
    if result.get("status") == "human_review_required":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
