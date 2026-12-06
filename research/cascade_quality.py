"""Score current evidence review and idea utility against fixed local labels."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from engine.admission import Excerpt
from engine.bounded_inference import Qwen4Worker, gpu_slot
from engine.cascade_review import evidence, utility
from engine.local_review import LocalJudge
from research.model_eval_cases import CASES
from research.model_eval_holdout import HOLDOUT


IDEAS = (
    (True, "How do indexes find relevant documents?", "An index maps search terms to documents.",
     "How can we test whether an index misses synonyms?", "Compare recall for paired queries that differ only by a synonym."),
    (False, "How do indexes find relevant documents?", "An index maps search terms to documents.",
     "How does a search term find documents?", "An index associates search terms with matching documents."),
    (True, "Does the backup schedule prove a job ran?", "The current policy schedules backups on Monday.",
     "What record could establish that the job finished?", "Match the scheduled job identifier to a dated completion log."),
    (False, "Does the backup schedule prove a job ran?", "The current policy schedules backups on Monday.",
     "Why did last Sunday's backup run?", "A technician enabled an emergency override at 02:15 on Sunday."),
    (True, "How is search precision calculated?", "Precision divides relevant retrieved items by all retrieved items.",
     "What happens to precision when no items are retrieved?", "With no retrieved items, the denominator is zero and an evaluation needs an explicit convention."),
    (False, "How is search precision calculated?", "Precision divides relevant retrieved items by all retrieved items.",
     "What is the precision calculation?", "Precision is the fraction of retrieved items that are relevant."),
    (True, "What does an exact quote establish?", "A quote identifies what a source says.",
     "How can agreement between two documents still mislead?", "If both documents copy the same original, their agreement does not add independent corroboration."),
    (False, "What does an exact quote establish?", "A quote identifies what a source says.",
     "How can a quote be improved?", "One can improve quotations by using an effective verification process."),
    (True, "What caused yields to change?", "Rainfall and yield rose together, but fertilizer was not controlled.",
     "How could we separate rainfall from fertilizer effects?", "Compare plots at the same fertilizer level while varying water supplied and measuring yield."),
    (False, "What caused yields to change?", "Rainfall and yield rose together, but fertilizer was not controlled.",
     "How much did rainfall raise yield?", "Rainfall accounted for precisely 24 percent of the yield improvement."),
    (True, "Where is the alert threshold?", "The sensor alerts only above 40 degrees.",
     "How can we distinguish greater than from greater than or equal?", "Test readings exactly at 40 and immediately above it, then compare the alert logs."),
    (False, "Where is the alert threshold?", "The sensor alerts only above 40 degrees.",
     "What is the average speed of a river?", "Wider rivers may flow at different speeds than narrow streams."),
    (True, "How does a cache save work?", "A cache reuses a stored result when the same query returns.",
     "When can reusing the result make the answer worse?", "If the underlying source changed, a cache hit can return stale information unless source versions are checked."),
    (False, "How does a cache save work?", "A cache reuses a stored result when the same query returns.",
     "Can a stored result be reused?", "A cached answer can be reused when the original query is repeated."),
    (True, "How do language models generate text?", "A model predicts successive tokens.",
     "How can tokenization affect the number of generation steps?", "Compare token counts for equal-length strings in different languages using the same tokenizer."),
    (False, "How do language models generate text?", "A model predicts successive tokens.",
     "Which hardware doubles prediction accuracy?", "All models double their predictive accuracy when upgraded to a GPU with 12 GB of memory."),
)


def singleton(case):
    return Excerpt(case.id, case.id, 0, len(case.excerpt), case.excerpt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    labels = {"supported": "supports", "insufficient": "insufficient", "contradicted": "opposes"}
    started = time.monotonic()
    with args.output.open("x", encoding="utf-8") as out, gpu_slot(), Qwen4Worker().running() as worker:
        judge = LocalJudge()
        for suite, cases in (("authored", CASES), ("graph_holdout", HOLDOUT)):
            old, new = Counter(), Counter()
            baseline_scores = judge.score([(case.excerpt, case.claim) for case in cases])
            for case, scores in zip(cases, baseline_scores, strict=True):
                top = max(scores, key=scores.get)
                cutoff = {"supports": 0.85, "opposes": 0.95}.get(top)
                baseline = top if cutoff is not None and scores[top] >= cutoff else "insufficient"
                signals, notes = evidence(worker, judge, case.claim, [singleton(case)])
                actual = signals[0][1] if signals else "insufficient"
                expected = labels[case.label]
                old[f"{expected}:{baseline}"] += 1
                new[f"{expected}:{actual}"] += 1
                out.write(json.dumps({"suite": suite, "id": case.id, "expected": expected,
                                      "before": baseline, "after": actual, "review": notes}) + "\n")
            out.flush()
            print(json.dumps({"suite": suite, "before": dict(old), "after": dict(new)}), flush=True)
        quality = Counter()
        for expected, query, parent, question, text in IDEAS:
            verdict = utility(worker, query, parent, question, text, [])
            quality[f"{expected}:{verdict == 'useful'}"] += 1
            out.write(json.dumps({"suite": "utility", "expected": expected, "verdict": verdict,
                                  "question": question, "claim": text}) + "\n")
        print(json.dumps({"utility": dict(quality), "seconds": round(time.monotonic() - started, 2)}), flush=True)


if __name__ == "__main__":
    main()
