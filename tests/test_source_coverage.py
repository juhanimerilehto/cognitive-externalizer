import json

import pytest

from engine.admission import Excerpt, Source, neighborhood, retrieve
from engine.evidence_workflow import run
from engine.knowledge import KnowledgeStore
from engine.source_coverage import occurrence_evidence, question_parts


class Worker:
    identity = "test"

    def __init__(self, choose=lambda payload: []):
        self.choose = choose
        self.calls = []

    def generate(self, messages, schema, budget):
        payload = json.loads(messages[1]["content"])
        self.calls.append(payload)
        return json.dumps({"ids": self.choose(payload)}), {"device": "test"}


def unused(_):
    pytest.fail("Root-only request loaded cascade models")


@pytest.mark.parametrize("query,count", [
    ("What were the roles of the retrieval index and the exact source quotation?", 2),
    ("Which motor starts first, and when does the fan stop?", 2),
    ("How are precision and recall calculated?", 0),
    ("How is a conflict between red and green signals handled?", 0),
])
def test_bounded_compound_question_split(query, count):
    assert len(question_parts(query)) == count


def test_each_part_gets_its_own_model_selection(tmp_path):
    source = tmp_path / "manual.txt"
    source.write_text("The intake pump circulates coolant. The relief valve vents trapped air.", encoding="utf-8")
    worker = Worker(lambda d: list(d["excerpts"])[:1])
    result = run(KnowledgeStore(tmp_path / "store"), worker, "What are the functions of the intake pump and the relief valve?",
                 source_paths=[source], hybrid=unused)
    assert result["answer_status"] == "source_quote"
    assert [row["quote"] for row in result["citations"]] == ["The intake pump circulates coolant.", "The relief valve vents trapped air."]
    assert len(worker.calls) == 2


def test_unanswered_part_is_visible(tmp_path):
    source = tmp_path / "manual.txt"
    source.write_text("The intake pump circulates coolant.", encoding="utf-8")
    result = run(KnowledgeStore(tmp_path / "store"), Worker(lambda d: list(d["excerpts"])[:1]),
                 "What are the functions of the intake pump and the relief valve?", source_paths=[source], hybrid=unused)
    assert result["answer_status"] == "partial_source_quote"
    assert result["inference"]["uncovered_parts"] == ["What are the functions of the relief valve?"]


def test_record_limit_is_not_a_positive_or_negative_event_claim(tmp_path):
    source = tmp_path / "manual.txt"
    text = "A Sunday backup ran under the prior policy. The archive has no execution records after March 1."
    source.write_text(text, encoding="utf-8")
    worker = Worker()
    result = run(KnowledgeStore(tmp_path / "store"), worker, "Did the backup run on Sunday under the current policy?",
                 source_paths=[source], hybrid=unused)
    assert result["answer_status"] == "source_limit"
    [hit] = result["citations"]
    assert "does not establish whether the event occurred" in result["answer"]
    assert text[hit["start"]:hit["end"]] == hit["quote"] == "The archive has no execution records after March 1."


def test_unrelated_records_gap_is_not_an_answer():
    source = Source("test", "manual.txt", "The audit calendar was rescheduled. The archive has no execution records after March 1.")
    query = "Did the backup run on Sunday?"
    _, gap = occurrence_evidence(query, [source], retrieve(query, [source]))
    assert gap is None


def test_record_gap_in_different_sentence_is_not_assumed_related():
    source = Source("test", "manual.txt", "The backup is scheduled for Friday. The inspection is a separate matter. "
                    "There are no execution records after March 1.")
    query = "Did the backup run?"
    _, gap = occurrence_evidence(query, [source], retrieve(query, [source]))
    assert gap is None


def test_schedule_question_can_use_a_schedule_but_occurrence_cannot():
    plan = Excerpt("plan", "source", 0, 31, "The backup is scheduled Friday.")
    actual = Excerpt("actual", "source", 32, 99, "The scheduled backup completed on Friday at 14:15.")
    assert occurrence_evidence("Was the backup scheduled?", [], [plan]) == ([plan], None)
    assert occurrence_evidence("Did the backup run?", [], [plan, actual]) == ([actual], None)


def test_paragraph_context_keeps_qualification_and_offsets():
    source = Source("test", "manual.txt", "Earlier log.\n\n  The server was replaced. Its thresholds did not change.\n\nOther work.")
    start = source.text.index("The server")
    hit = neighborhood(source, start, start + len("The server was replaced."))
    assert source.text[hit.start:hit.end] == hit.text == "The server was replaced. Its thresholds did not change."
