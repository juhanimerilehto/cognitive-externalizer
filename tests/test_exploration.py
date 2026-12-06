import json
from contextlib import closing

import pytest

from engine.evidence_workflow import run
from engine.exploration import critical_reason
from engine.knowledge import KnowledgeStore


class ScriptedWorker:
    identity = "unit-test"

    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def generate(self, messages, schema, output_limit):
        self.calls.append((json.loads(messages[1]["content"]), output_limit))
        return json.dumps(next(self.responses)), {"device": "unit-test"}


def idea(question, hypothesis, parent=1):
    return {"parent": parent, "question": question, "hypothesis": hypothesis}


def test_three_steps_and_traceable_local_lead(tmp_path):
    library = tmp_path / "sources"
    library.mkdir()
    content = "A retrieval index maps terms to passages.\n\nContext windows limit prompt size."
    (library / "notes.txt").write_bytes(content.encode("utf-8"))
    store = KnowledgeStore(tmp_path / "store")
    worker = ScriptedWorker(
        {"ids": ["E1"]},
        {"ideas": [idea("How do context windows affect retrieval?", "Context windows may limit the passages used.")]},
        {"ideas": [idea("How could passage ranking help?", "Ranking passages may preserve the most relevant context.")]},
        {"ideas": [idea("What could mislead a ranker?", "Shared terms can hide different meanings across passages.")]},
    )
    result = run(store, worker, "What is a retrieval index?", depth=3, library=library)
    assert result["cascade"]["reached_depth"] == result["cascade"]["hypotheses"] == 3
    assert len(result["citations"]) == 1
    assert len(result["hypothesis_ids"]) == 3
    assert [data["step"] for data, _ in worker.calls[1:]] == [1, 2, 3]
    with closing(store.connect()) as db:
        rows = list(db.execute("SELECT child, parent, depth FROM exploration ORDER BY depth"))
        assert [row["depth"] for row in rows] == [1, 2, 3]
        assert rows[0]["parent"] == result["statement_ids"][0]
        assert rows[1]["parent"] == rows[0]["child"]
        assert rows[2]["parent"] == rows[1]["child"]
        assert db.execute("SELECT count(*) FROM relations").fetchone()[0] == 0
    hits = store.search("context windows", 10)
    assert any(node.get("epistemic_label") == "hypothesis" for node in hits["matched_nodes"])
    leads = hits["evidence_leads"]
    assert leads
    assert all(content[lead["start"]:lead["end"]] == lead["quote"] for lead in leads)
    assert "Local evidence leads" in result["report"]
    assert "Derived from: Context windows may limit the passages used." in result["report"]
    evidence_file = library / "notes.txt"
    evidence_file.unlink()
    second = run(store, ScriptedWorker({"ids": ["E1"]}), "retrieval index", library=library)
    assert second["citations"][0]["quote"] == "A retrieval index maps terms to passages."


def test_invalid_child_does_not_discard_valid_root(tmp_path):
    store = KnowledgeStore(tmp_path)
    worker = ScriptedWorker(
        {"proposals": [{"kind": "claim", "text": "Networks can represent relationships."}], "relations": []},
        {"ideas": [idea("What would improve the representation?", "Graph neighborhoods may expose missing context.")]},
        {"ideas": [idea("What fails with missing context?", "Missing context leads to ambiguous records.", parent=2)]},
    )
    result = run(store, worker, "What do networks represent?", depth=3)
    assert result["committed"] and result["cascade"]["reached_depth"] == 1
    assert result["cascade"]["stages"][-1]["status"] == "incomplete"
    assert len(result["hypothesis_ids"]) == 2
    assert not result["citations"]


def test_repeated_idea_does_not_branch(tmp_path):
    worker = ScriptedWorker(
        {"proposals": [{"kind": "claim", "text": "Networks represent relationships."}], "relations": []},
        {"ideas": [idea("What else can networks represent?", "Relationships are represented by networks.")]},
        {"ideas": []},
    )
    result = run(KnowledgeStore(tmp_path), worker, "What do networks represent?", depth=3)
    assert result["cascade"]["reached_depth"] <= 1
    assert len(worker.calls) <= 3


def test_hypotheses_do_not_replace_missing_cited_answer(tmp_path):
    source = tmp_path / "notes.txt"
    source.write_text("Clouds contain water droplets.", encoding="utf-8")
    worker = ScriptedWorker({"ideas": [idea("Can graphs contain cycles?", "Some graphs may contain directed cycles.")]})
    result = run(KnowledgeStore(tmp_path / "store"), worker, "How do graphs represent connections?",
                 source_paths=[source], depth=1)
    assert result["committed"] and result["status"] == "insufficient"
    assert result["cascade"]["hypotheses"] == 1
    assert not result["citations"]


def test_network_store_rejected_before_io():
    with pytest.raises(ValueError, match="Network paths"):
        KnowledgeStore(r"\\server\share\cognitive-externalizer")


@pytest.mark.parametrize("query,flag", [
    ("Should we disconnect life support?", False),
    ("Please make the irreversible decision now", True),
])
def test_critical_request_does_not_start_model(tmp_path, query, flag):
    store = KnowledgeStore(tmp_path)
    worker = ScriptedWorker()
    result = run(store, worker, query, depth=3, critical=flag)
    assert result["status"] == "human_review_required" and not result["committed"]
    assert not worker.calls
    with closing(store.connect()) as db:
        assert db.execute("SELECT count(*) FROM statements").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM attempts").fetchone()[0] == 1


def test_general_existential_topic_does_not_require_review():
    assert critical_reason("What is existential risk?") is None
