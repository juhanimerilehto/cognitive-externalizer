import json
from contextlib import closing

import pytest

from engine.admission import Excerpt, Source, retrieve
from engine.cascade_review import evidence, opposition_concern, scope_allows, utility
from engine.knowledge import KnowledgeStore


def excerpt(text, key="e"):
    return Excerpt(key, "source", 0, len(text), text)


class Worker:
    def __init__(self, value):
        self.value = value
        self.calls = []

    def generate(self, messages, schema, budget):
        self.calls.append((json.loads(messages[1]["content"]), budget))
        return json.dumps(self.value), {}


class Judge:
    def __init__(self, **scores):
        self.scores = dict(supports=0.01, opposes=0.01, insufficient=0.01) | scores

    def score(self, pairs):
        return [self.scores for _ in pairs]


@pytest.mark.parametrize("claim,quote", [
    ("A backup ran at 02:15.", "The schedule lists a Monday backup at 02:00."),
    ("The report confirmed damage.", "An operator reported equipment damage."),
    ("Rainfall caused changes in the yield.", "Rainfall and yield correlated."),
    ("The model needs 12 GB of memory.", "The model previously ran with 8 GB of memory."),
    ("Checking cited text would increase both precision and recall.", "Recall is the retrieved proportion among relevant items. The auditor checks cited text."),
    ("Accepted commits always introduce one new node.", "The application saves one graph revision per accepted commit."),
])
def test_scope_guard_abstains_even_if_both_models_would_approve(claim, quote):
    worker = Worker({"label": "supports"})
    signals, trace = evidence(worker, Judge(supports=0.99), claim, [excerpt(quote)])
    assert not signals and not worker.calls
    assert trace[0]["decision"] == "scope_mismatch"


@pytest.mark.parametrize("label", ["supports", "opposes"])
def test_source_signal_requires_matching_verdict(label):
    hit = excerpt("The alert threshold is 40 degrees.")
    claim = "The threshold is 40 degrees."
    signals, trace = evidence(Worker({"label": "insufficient"}), Judge(**{label: 0.99}), claim, [hit])
    assert not signals and trace[0]["decision"] == "no_agreement"
    signals, trace = evidence(Worker({"label": label}), Judge(**{label: 0.99}), claim, [hit])
    assert signals == [(hit, label, 0.99)]
    assert trace[0]["decision"] == "corroborating_signal"


def test_invalid_label_response_fails_closed():
    worker = Worker({"labels": ["supports", "opposes"]})
    signals, trace = evidence(worker, Judge(supports=0.99), "A term index maps words to documents.",
                              [excerpt("A term index maps words to documents.")])
    assert not signals and trace[0]["decision"] == "review_unavailable"


def test_cpu_abstention_avoids_gpu_call():
    worker = Worker({"label": "supports"})
    signals, trace = evidence(worker, Judge(insufficient=0.99), "An index transforms its source.",
                              [excerpt("A term index maps words to documents.")])
    assert not signals and not worker.calls
    assert trace[0]["decision"] == "no_cpu_signal"


def test_evidence_keeps_candidate_mapping_after_prefilter():
    worker = Worker({"label": "supports"})
    a = excerpt("A sensor reads at 80 degrees.", "a")
    b = excerpt("A sensor reads at 40 degrees.", "b")
    signals, trace = evidence(worker, Judge(supports=0.99), "The sensor recorded a reading of 40 degrees.", [a, b])
    assert worker.calls[0][0]["passage"] == b.text
    assert signals[0][0].id == "b"
    assert [row["decision"] for row in trace] == ["scope_mismatch", "corroborating_signal"]


def test_utility_verdict_validated_and_received_context():
    known = [{"claim": "The sensor has a threshold."}]
    worker = Worker({"verdict": "covered"})
    assert utility(worker, "How does it work?", "The sensor sends alerts.",
                   "What causes alerts?", "The sensor detects events.", known) == "covered"
    assert worker.calls[0][0]["nearby_notes"] == known
    assert utility(Worker({"verdict": "unknown"}), "Root", "Seed", "Follow-up?", "Claim.", []) == "unavailable"


def test_context_preserves_exact_offsets_and_does_not_cross_paragraphs():
    text = "  The policy schedules a backup.  The archive has no execution records.\r\n\r\nUnrelated weather note."
    source = Source("local", "notes.txt", text)
    windows = retrieve("backup execution record", [source], limit=9, context=True)
    assert any("backup.  The archive" in item.text for item in windows)
    assert all(text[item.start:item.end] == item.text for item in windows)
    assert not any("weather" in item.text for item in windows)


def test_scope_guard_does_not_treat_missing_number_as_opposition():
    # This gate may block support; opposite meaning is still a two-model decision.
    assert not scope_allows("The upper bound is 50.", "The upper bound is unknown.", "supports")


def test_unresolved_strong_opposition_is_a_concern_not_a_signal():
    worker = Worker({"label": "insufficient"})
    signal, notes = evidence(worker, Judge(opposes=0.98), "The schedule forbids any Sunday backup.",
                             [excerpt("The policy permits a Sunday backup when an operator requests it.")])
    assert not signal and opposition_concern(notes)
    assert not opposition_concern([{**notes[0], "second": "supports"}])
    assert not opposition_concern([{**notes[0], "score": 0.91}])


def test_store_rejects_mismatched_review_excerpt_even_without_root_citation(tmp_path):
    store = KnowledgeStore(tmp_path)
    with pytest.raises(ValueError, match="Excerpt does not match"):
        store.commit("id", "query", "topic", "test", "note", {}, [Source("source", "note.txt", "Original sentence.")],
                     [excerpt("Changed sentence.")], [], [])
    with closing(store.connect()) as db:
        assert db.execute("SELECT count(*) FROM sessions").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM sources").fetchone()[0] == 0
