from contextlib import closing
import json

import numpy as np
import pytest

from engine.expansion_limits import StressLimits
from engine.evidence_workflow import run
from engine.hybrid_exploration import Curation
from engine.knowledge import KnowledgeStore


class Worker:
    identity = "scripted-local"
    slots = 1

    def generate(self, messages, schema, budget):
        data = json.loads(messages[-1]["content"])
        if budget == 384:
            return '{"proposals":[],"relations":[]}', {}
        if budget == 32:
            return '{"verdict":"useful"}', {}
        if "observable symptom" not in data["angle"] and not data["parent"]["question"]:
            return '{"question":"No new question","hypothesis":"No new hypothesis"}', {}
        previous = data["parent"]["question"] or "Step 0?"
        level = int(previous.split()[1].rstrip("?")) + 1
        return json.dumps({"question": f"Step {level} next?", "hypothesis": f"A traceable new idea at level {level}."}), {}


class Encoder:
    identity = "test-encoder"

    def encode(self, texts):
        return np.ones((len(texts), 2)) / np.sqrt(2)


class Judge:
    identity = "test-judge"

    def score(self, pairs):
        return [{"supports": 0, "opposes": 0, "insufficient": 1} for _ in pairs]


def test_extended_store_refuses_prior_schema_without_modifying_it(tmp_path):
    store = KnowledgeStore(tmp_path)
    with pytest.raises(ValueError, match="previously extended store"):
        KnowledgeStore(tmp_path, extended=True)
    with closing(store.connect()) as db:
        assert "BETWEEN 1 AND 3" in db.execute("SELECT sql FROM sqlite_master WHERE name='exploration'").fetchone()[0]


def test_stalled_level_retry_and_deep_parent_links(tmp_path):
    class Script(Worker):
        slots = 4

    worker = Script()
    store = KnowledgeStore(tmp_path, extended=True)
    result = run(store, worker, "How does the test work?", depth=8,
                 hybrid=lambda rows: (worker, Curation(Encoder(), Judge(), rows)), stress=StressLimits())
    assert result["cascade"]["reached_depth"] == 8
    stages = result["cascade"]["stages"]
    assert [(stage["depth"], stage["attempt"]) for stage in stages[:3]] == [(1, 1), (1, 2), (2, 1)]
    assert stages[0]["new_question_branches"] == 0
    with closing(store.connect()) as db:
        links = db.execute("SELECT child, parent, depth FROM exploration ORDER BY depth").fetchall()
        assert [row["depth"] for row in links] == list(range(1, 9))
        assert links[0]["parent"] is None
        assert all(child["parent"] == parent["child"] for parent, child in zip(links, links[1:]))
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_unextended_path_still_rejects_deep_cascade(tmp_path):
    with pytest.raises(ValueError, match="between 0 and 3"):
        run(KnowledgeStore(tmp_path), Worker(), "How does the test work?", depth=4)


def test_stress_deadline_does_not_schedule_another_round(tmp_path, monkeypatch):
    import engine.hybrid_exploration as exploration

    class NoGeneration(Worker):
        def generate(self, messages, schema, budget):
            pytest.fail("Generation started after the stress deadline")

    monkeypatch.setattr(exploration.time, "monotonic", lambda: 31)
    worker = NoGeneration()
    steps, stages = exploration.explore_hybrid(worker, worker, Curation(Encoder(), Judge(), []),
                                               "How does the test work?", [], [], {}, 8, 0,
                                               stress=StressLimits(seconds=30))
    assert not steps
    assert stages == [{"depth": 1, "attempt": 1, "status": "budget_exhausted"}]


@pytest.mark.parametrize("seconds,retries,width", [(0, 0, 1), (480, 3, 1), (480, 1, 7)])
def test_stress_bounds(seconds, retries, width):
    with pytest.raises(ValueError, match="Stress bounds"):
        StressLimits(seconds, retries, width)
