from contextlib import closing
import json
import threading

import numpy as np
import pytest

from engine.evidence_workflow import run
from engine.hybrid_exploration import Curation, max_overlap, scope
from engine.knowledge import KnowledgeStore


class Encoder:
    identity = "test-encoder"

    def encode(self, texts):
        return np.ones((len(texts), 2)) / np.sqrt(2)


class Judge:
    identity = "test-judge"

    def __init__(self, scores=None):
        self.scores = scores or {}

    def score(self, pairs):
        return [self.scores.get((a, b), {"supports": 0.0, "opposes": 0.0, "insufficient": 1.0}) for a, b in pairs]


def probabilities(label, confidence):
    return {key: confidence if key == label else 0.0 for key in ("supports", "insufficient", "opposes")}


def row(text, question=None):
    return {"text": text, "question": question, "status": "unverified", "id": "prior"}


@pytest.mark.parametrize("a,b", [
    ("A node can be reused.", "A node cannot be reused."),
    ("The timeout is 10 seconds.", "The timeout is 100 seconds."),
    ("All exports include citations.", "Some exports include citations."),
    ("The report is written before the commit.", "The report is written after the commit."),
    ("The budget decreases with use.", "The budget increases with use."),
    ("The marker is -1 degrees.", "The marker is 1 degrees."),
    ("The trigger is when temperature > 40.", "The trigger is when temperature < 40."),
])
def test_scope_changes_survive_even_if_judge_is_wrong(a, b):
    assert scope(a) != scope(b)
    judge = Judge({pair: probabilities("supports", 0.99) for pair in ((a, b), (b, a))})
    assert Curation(Encoder(), judge, [row(a)]).repeat(b, "How does this work?") == (None, None)


def test_reuse_requires_both_directions():
    a = "A retrieval index maps terms to documents."
    b = "An index associates search words with documents."
    memory = [row(a, "What does the index map?")]
    scores = {(a, b): probabilities("supports", 0.99), (b, a): probabilities("supports", 0.87)}
    assert Curation(Encoder(), Judge(scores), memory).repeat(b, "How are terms associated?") == (None, None)
    scores[b, a] = probabilities("supports", 0.98)
    match, method = Curation(Encoder(), Judge(scores), memory).repeat(b, "How are terms associated?")
    assert match.id == "prior" and method == "bidirectional_entailment"


def test_empty_memory_does_not_invent_a_match():
    assert Curation(Encoder(), Judge(), []).repeat("The index maps terms.", "What does the index do?") == (None, None)


def test_concurrent_hybrid_keeps_reviews_advisory(tmp_path):
    barrier = threading.Barrier(3, timeout=5)
    citation = "Indexes map terms to documents."
    original = "A term index associates a word with the documents that contain it."
    alternative = "A term index may miss related documents that use different vocabulary."
    source = tmp_path / "notes.txt"
    source.write_text(citation, encoding="utf-8")
    workers_seen = set()

    class Worker:
        identity = "test-gpu"

        def generate(self, messages, schema, output_limit):
            payload = json.loads(messages[1]["content"])
            if output_limit == 64:
                return '{"ids":["E1"]}', {}
            if output_limit == 32:
                if "passage" in payload:
                    return '{"label":"supports"}', {}
                return '{"verdict":"useful"}', {}
            workers_seen.add(threading.get_ident())
            barrier.wait()
            assert payload["already_covered"][0]["claim"] == citation
            data = ("How does a term index locate its documents?", original)
            return json.dumps(dict(zip(("question", "hypothesis"), data))), {"device": "gpu"}

    class Scout:
        identity = "test-cpu"
        slots = 2

        def generate(self, messages, schema, output_limit):
            workers_seen.add(threading.get_ident())
            barrier.wait()
            payload = json.loads(messages[1]["content"])
            if "edge case" in payload["angle"]:
                data = ("What can the term index miss?", alternative)
            else:
                data = ("Which documents does a word map to?", original)
            return json.dumps(dict(zip(("question", "hypothesis"), data))), {"device": "cpu"}

    store = KnowledgeStore(tmp_path / "store")
    result = run(store, Worker(), "How do indexes map documents?", source_paths=[source], depth=1,
                 hybrid=lambda rows: (Scout(), Curation(Encoder(), Judge({
                     (citation, original): probabilities("supports", 0.98),
                 }), rows)))
    assert len(workers_seen) == 3
    assert result["answer_status"] == "source_quote"
    stage = result["cascade"]["stages"][0]
    assert stage["generation_slots"] == 3
    assert stage["peak_in_flight"] == 3
    assert stage["hypotheses"] == 2
    assert [row["decision"] for row in stage["candidates"]].count("reused") == 1
    with closing(store.connect()) as db:
        assert db.execute("SELECT count(*) FROM statements WHERE status='unverified'").fetchone()[0] == 2
        assert db.execute("SELECT judgment FROM exploration_assessments").fetchone()[0] == "supports"
    assert "Advisory source assessment" in result["report"]


def test_critical_hold_never_initializes_hybrid(tmp_path):
    def forbidden(*args):
        pytest.fail("critical hold loaded models")

    worker = type("Worker", (), {"identity": "test", "generate": forbidden})()
    result = run(KnowledgeStore(tmp_path), worker, "Should we disconnect life support?", depth=3, hybrid=forbidden)
    assert result["status"] == "human_review_required"


def test_peak_overlap_counts_concurrency_not_total_calls():
    assert max_overlap([(0.0, 1.0), (0.25, 0.5), (1.0, 2.0)]) == 2


def test_prior_question_is_in_semantic_context():
    curator = Curation(Encoder(), Judge(), [row("An index is not itself a source.", "What does an index prove?")])
    curator.add("An index is not itself a source.", "prior", "unverified")
    context = curator.context("Is index search evidence?")
    assert context[0]["question"] == "What does an index prove?"
    assert context[0]["status"] == "unverified"


def test_current_and_prior_question_can_be_matched_without_equating_answers():
    query = "How can we test the router?"
    text = "Checking the output helps test the router."
    curator = Curation(Encoder(), Judge(), [row(text, query)])
    assert curator.covered_question(query).id == "prior"
    assert curator.repeat("The router can be tested using a profiler.", query) == (None, None)


def test_loopback_handler_disallows_redirect():
    from engine.bounded_inference import NoRedirects

    assert NoRedirects().redirect_request(None, None, 302, "Found", {}, "https://example.com/") is None


def test_hybrid_rejects_truncated_text_inside_valid_json(tmp_path):
    class Worker:
        identity = "test"
        slots = 1

        def generate(self, messages, schema, output_limit):
            if output_limit == 384:
                return '{"proposals":[],"relations":[]}', {}
            return '{"question":"Can the index find related documents?","hypothesis":"The index may lose the rele"}', {}

    worker = Worker()
    result = run(KnowledgeStore(tmp_path), worker, "How does a search index work?", depth=1,
                 hybrid=lambda rows: (worker, Curation(Encoder(), Judge(), rows)))
    assert result["answer_status"] == "insufficient"
    assert result["cascade"]["hypotheses"] == 0
    assert {row["decision"] for row in result["cascade"]["stages"][0]["candidates"]} == {"incomplete_hypothesis"}
