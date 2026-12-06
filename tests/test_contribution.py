from contextlib import closing
import json

import numpy as np
import pytest

from engine.admission import Excerpt
from engine.cascade_review import evidence
from engine.contribution import Contribution, admissible, anchored_plan, arithmetic, assess
from engine.evidence_workflow import run
from engine.exploration import Step
from engine.hybrid_exploration import Curation
from engine.knowledge import KnowledgeStore


class Worker:
    def __init__(self, value):
        self.value = value

    def generate(self, messages, schema, budget):
        return json.dumps(self.value), {}


@pytest.mark.parametrize("claim, expected", [
    ("4 out of 20 is 0.25.", "incorrect"), ("4 out of 20 is 0.2.", "ratio_checked"),
    ("8/20 = 40%.", "ratio_checked"), ("8/20 = 80%.", "incorrect"),
    ("1/3 = 33%.", "ratio_checked"), ("1/0 = 0.", "incorrect"),
    ("On 05/20 the backup ran.", "not_checked"),
    ("4 of 20 is a set of items.", "not_checked"),
])
def test_arithmetic(claim, expected):
    assert arithmetic(claim) == expected


def test_requires_delta_and_real_comparison_id():
    def check(value, notes=()):
        return assess(Worker(value), "root", "parent", "question?", "claim", notes, [])

    fields = {"kind": "hypothesis", "delta": "", "check": ""}
    assert check({**fields, "verdict": "covered", "match": 2}, [{"n": 1}]) is None
    assert check({**fields, "verdict": "add", "match": 0}) is None
    assert check({**fields, "verdict": "covered", "match": 1}, [{"n": 1}]).match == 1


def test_plan_cannot_claim_proof():
    new = Contribution(verdict="add", match=0, kind="test_plan", delta="Compare two matched plots.",
                       check="Measure fruit yield after treatment.")
    assert admissible("This proves fertilizer caused the observed yield change.", new) == "plan_overclaim"
    assert admissible("Check the archive. Observable: No record confirms the backup never ran.", new) == "plan_overclaim"
    assert admissible("Check the archive. If records exist, the policy was overridden; if not, the policy held.", new) == "plan_overclaim"
    assert admissible("Compare fertilizer and yield data. Correlate timing with spikes to distinguish cause from rainfall.", new) == "plan_overclaim"


def test_derivation_requires_an_explicit_checked_calculation():
    result = Contribution(verdict="add", match=0, kind="derivation", delta="Computes recall for the cited counts.",
                          check="Compare against the stated recall formula.")
    assert admissible("Recall would rise.", result) == "derivation_not_checked"
    assert admissible("Recall is 8/20 = 40%.", result) is None


def test_source_anchored_plans_preserve_boundary_and_missing_record():
    quote = "The garden sensor sends a high-temperature alert only when its reading is strictly above 40 degrees Celsius."
    plan = anchored_plan("What happens above the sensor threshold?", quote)
    assert "exactly 40 degrees Celsius and just higher" in plan[1]
    assert "no alert of this type" in plan[2][2]
    assert anchored_plan("How does the orchard yield change?", quote) is None
    backup = anchored_plan("Did the backup run?", "The archive has no execution records after March 1.")
    assert "completion status" in backup[1] and "remains unknown" in backup[2][2]


def test_conservative_support_does_not_promote_related_text():
    judge = type("Judge", (), {"score": lambda self, pairs: [{"supports": 0.99} for _ in pairs]})()
    hit = Excerpt("id", "source", 0, 40, "Inspection was postponed.")
    hits, notes = evidence(Worker({"label": "supports"}), judge, "The report is accurate.", [hit], exact_support=True)
    assert not hits and notes[0]["decision"] == "support_not_direct_quote"


def test_old_topical_memory_and_typed_contribution(tmp_path):
    store = KnowledgeStore(tmp_path)
    store.commit("one", "root", "topic", "model", "report", {}, [], [],
                 [("claim", "Fertilizer trials can control rainfall.", None)], [],
                 [Step(0, None, 1, "How can we isolate fertilizer effects?", (), (),
                       ("test_plan", "Control rainfall across plots.", "Compare fruit yield by fertilizer dose."))])
    store.commit("two", "root", "topic", "model", "report", {}, [], [], [("claim", "The bakery opened.", None)], [])
    rows = store.exploration_memory("Compare fertilizer effects", recent=1, relevant=1)
    assert [row["text"] for row in rows] == ["The bakery opened.", "Fertilizer trials can control rainfall."]
    assert rows[-1]["contribution_kind"] == "test_plan"
    assert rows[-1]["observable_check"] == "Compare fruit yield by fertilizer dose."
    with closing(store.connect()) as db:
        assert db.execute("SELECT kind FROM exploration_contributions").fetchone()[0] == "test_plan"
        assert not db.execute("PRAGMA foreign_key_check").fetchall()


def test_only_anchored_plan_persists_without_becoming_fact_or_frontier(tmp_path):
    class Planner:
        identity = "scripted-local"
        slots = 1

        def generate(self, messages, schema, budget):
            value = {
                384: {"proposals": [], "relations": []},
                64: {"ids": []},
                175: {"question": "Which archive records completed backups?",
                      "action": "Inspect the archive for a dated completion log.",
                      "observation": "Match the logged completion status with the job identifier."},
                150: {"question": "No new question", "hypothesis": "No new hypothesis"},
                100: {"verdict": "add", "match": 0, "delta": "Distinguishes scheduled work from completed jobs."},
            }[budget]
            return json.dumps(value), {}

    encoder = type("Encoder", (), {"identity": "encoder", "encode": lambda self, texts: np.ones((len(texts), 2)) / np.sqrt(2)})()
    judge = type("Judge", (), {"identity": "judge", "score": lambda self, pairs: [{"supports": 0.0} for _ in pairs]})()
    model = Planner()
    store = KnowledgeStore(tmp_path)
    source = tmp_path / "manual.txt"
    source.write_text("The backup is scheduled for Friday. The archive has no backup execution records.", encoding="utf-8")
    result = run(store, model, "Did the backup run?", source_paths=[source], depth=3,
                 hybrid=lambda rows: (model, Curation(encoder, judge, rows, contributions=True)))
    assert result["cascade"]["reached_depth"] == 1
    assert result["cascade"]["hypotheses"] == 0 and result["cascade"]["proposed_tests"] == 1
    assert len(result["proposed_test_ids"]) == 1 and not result["hypothesis_ids"]
    assert len(result["cascade"]["stages"]) == 1
    assert result["cascade"]["stages"][0]["new_question_branches"] == 0
    assert result["cascade"]["stages"][0]["anchored_test_plans"] == 1
    assert any(note["decision"] == "retained_unverified_plan" for note in result["cascade"]["stages"][0]["candidates"])
    assert "**Proposed test:**" in result["report"] and "not a test result" in result["report"]
    search = store.search("archive completion log", 5)
    assert search["matched_nodes"][0]["epistemic_label"] == "proposed_test"
    link = search["exploration_links"][0]
    assert "execution remains unknown" in link["observable_check"]
    assert link["contribution_kind"] == "test_plan"
    repeated = run(store, model, "Did the backup run?", source_paths=[source], depth=3,
                   hybrid=lambda rows: (model, Curation(encoder, judge, rows, contributions=True)))
    assert repeated["cascade"]["proposed_tests"] == 0
    assert repeated["answer_status"] == "source_limit"
