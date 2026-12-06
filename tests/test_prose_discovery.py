from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from engine.admission import read_library, read_sources
from engine.evidence_workflow import run
from engine.exploration import Step
from engine.knowledge import KnowledgeStore
from engine.prose_discovery import compile_prose, fact
from research.prose_discovery_benchmark import CASES, HOLDOUT
from research.prose_discovery_stress import check


FIXTURES = Path(__file__).resolve().parents[1] / "research/fixtures/prose_discovery"
TELESCOPE = "What could block bench release in telescope manual?"


class Abstain:
    identity = "abstain"

    def generate(self, *_):
        return '{"ids":[]}', {}


def isolate_open_path(monkeypatch):
    import engine.hybrid_exploration

    monkeypatch.setattr(engine.hybrid_exploration, "explore_hybrid", lambda *_a, **_kw: ([], []))
    scout = SimpleNamespace(identity="scout", slots=1)
    curator = SimpleNamespace(contributions=True, encoder=scout, judge=scout)
    return lambda _: (scout, curator)


def test_fresh_prose_puzzles_and_adversarial_controls():
    premises = compile_prose(read_library(FIXTURES))

    def proved(query):
        return {(p.rule, p.depth, p.chain[-1]) for group in premises.discover(query, 3).values() for p in group}

    assert proved(TELESCOPE) == {("requires", 1, "calibration card"), ("requires", 2, "reference board"),
                                ("requires", 3, "marker kit"), ("blocked", 2, "calibration card")}
    assert proved("What does kiln intake depend on in pottery workshop?") == {
        ("requires", 1, "batch ticket"), ("requires", 2, "tray label"),
    }
    assert proved("What could block bench release in fleet notes?") == {("requires", 1, "loading strap")}
    assert proved("What does cart staging require?") == {("requires", 1, "floor marker")}
    assert proved("What could block rack intake?") == {("requires", 1, "clamp")}
    for query in ("What blocks bench release?", "What blocks field release?", "What blocks launch release?",
                  "What does parcel intake require?", "What does frame release require?", "What blocks lamp release?"):
        assert proved(query) == set(), query


@pytest.mark.parametrize("library,cases", [(FIXTURES, CASES), (FIXTURES.with_name("prose_discovery_holdout"), HOLDOUT)])
def test_end_to_end_labelled_corpora_and_reuse(tmp_path, monkeypatch, library, cases):
    store = KnowledgeStore(tmp_path)
    for pass_number in (1, 2):
        for query, scope, root, expected in cases:
            result = run(store, Abstain(), query, library=library, hybrid=isolate_open_path(monkeypatch), depth=3)
            assert result["committed"]
            checked = result["checked_discoveries"]
            assert {(item["rule"], item["depth"], item["chain"][-1]) for item in checked} == expected, query
            assert all(item["scope"] == scope and item["chain"][0] == root for item in checked)
            assert len(result["checked_discovery_ids"]) == (len(expected) if pass_number == 1 else 0)
            assert all(item["reused"] == (pass_number > 1) for item in checked)


@pytest.mark.parametrize("text", [
    "The panel needs at least four bolts.",
    "The panel needs voltage between five and eight.",
    "The panel needs a card or a key.",
    "The panel needs a card before the review.",
    "The panel needs a card yesterday.",
    "The panel may need a card.",
    "The panel needs a card!",
    "The panel needs a card for bench use.",
    "The report states the panel needs a card.",
    "The panel needs review approval if the fuse is open.",
    "The panel needs a card, according to last year's procedure.",
    "The panel needs 3.5 volts.",
    "According to a procedure the panel needs a card.",
    "The panel needs a card daily.",
    "The panel needs a card later.",
    "The report suggests the panel needs a card.",
])
def test_skip_unsupported_sentence_shapes(text):
    assert fact(text) is None


def test_exact_provenance_novelty_and_refresh(tmp_path, monkeypatch):
    source = tmp_path / "bench-manual.txt"
    initial = "Deck release needs a frame check. The frame check depends on a green card. The green card is unavailable."
    source.write_bytes((initial + "\r\n").encode())
    store = KnowledgeStore(tmp_path / "db")
    hybrid = isolate_open_path(monkeypatch)

    def checked():
        return run(store, Abstain(), "What could block deck release?", source_paths=[source], depth=3, hybrid=hybrid)

    first = checked()
    assert first["answer_status"] == "source_relative_hypothesis"
    assert len(first["checked_discovery_ids"]) == 2
    assert "same operating context" in first["report"]
    second = checked()
    assert second["inference"]["prose_discovery"]["reused"] == 2
    assert not second["checked_discovery_ids"]
    source.write_bytes(("This is the bench manual.\r\n\r\n" + initial + "\r\n").encode())
    refreshed = checked()
    assert sorted(refreshed["refreshed_discovery_ids"]) == sorted(first["checked_discovery_ids"])
    assert not refreshed["checked_discovery_ids"]
    source.write_bytes(initial.replace("is unavailable", "is available").encode())
    current = checked()
    assert [row["rule"] for row in current["checked_discoveries"]] == ["requires"]
    with closing(store.connect()) as db:
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        assert db.execute("SELECT COUNT(*) FROM statements").fetchone()[0] == 2
        assert db.execute("SELECT COUNT(*) FROM discovery_inputs").fetchone()[0] == 4
        for offset, end, quote, text in db.execute(
            "SELECT e.start,e.end,e.text,s.text FROM excerpts e JOIN sources s ON s.id=e.source_id"
        ):
            assert text[offset:end] == quote


def test_transaction_rejects_proof_after_prose_qualification(tmp_path):
    source = tmp_path / "bench-manual.txt"
    source.write_text("Deck release needs a frame check. The frame check depends on a green card.", encoding="utf-8")
    originals = read_sources([source])
    premises = compile_prose(originals)
    query = "What does deck release require?"
    proof = premises.discover(query, 3)[1][0]
    excerpts = [premises.records[item].excerpt for item in proof.premise_ids]
    source.write_text("Deck release needs a frame check. The frame check may need a green card.", encoding="utf-8")
    current = read_sources([source])
    store = KnowledgeStore(tmp_path / "db")
    with pytest.raises(ValueError, match="Invalid checked discovery proof"):
        store.commit("id", query, "topic", "test", "", {}, originals, excerpts, [("claim", proof.text, None)], [],
                     [Step(0, None, proof.depth, query, proof.premise_ids, proof=proof)],
                     prose_session=True, prose_sources=current)
    with closing(store.connect()) as db:
        assert db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0


def test_code_quoted_block_and_mixed_scope_are_not_premises(tmp_path):
    source = tmp_path / "manual.txt"
    source.write_text("Intro.\n\n```\n\nDeck release needs a frame check.\n\n"
                      "The frame check depends on a green card.\n\n```\n", encoding="utf-8")
    assert not compile_prose(read_sources([source])).records
    source.write_text("> Deck release needs a frame check.\n> The frame check depends on a green card.\n",
                      encoding="utf-8")
    assert not compile_prose(read_sources([source])).records


@pytest.mark.parametrize("text", [
    "# Setup\n\nDeck release needs a frame check.\n\n# Teardown\n\nThe frame check depends on a green card.",
    "# Historical notes\n\n## Setup\n\nDeck release needs a frame check. The frame check depends on a green card.",
    "Deck release needs a frame check. The frame check depends on a green card.\n\nThat is no longer true.",
    "Deck release needs a frame check. The frame check depends on a green card.\n\nThe green card rule was suspended.",
    "    Deck release needs a frame check.\n    The frame check depends on a green card.",
    "According to a procedure,\nDeck release needs a frame check. The frame check depends on a green card.",
    "Deck release needs a frame check. The frame check depends on a green card.\n\nThe green card can be omitted.",
])
def test_context_does_not_disappear_when_a_paragraph_or_heading_changes(tmp_path, text):
    source = tmp_path / "manual.txt"
    source.write_text(text, encoding="utf-8")
    assert not compile_prose(read_sources([source])).discover("What could block deck release?", 3)


def test_identical_display_names_in_different_corpora_do_not_share_identity(tmp_path):
    proofs = []
    for folder in ("ops-a", "ops-b"):
        root = tmp_path / folder
        root.mkdir()
        source = root / "manual.txt"
        source.write_text("Deck release needs a frame check. The frame check depends on a green card.", encoding="utf-8")
        proofs.append(compile_prose(read_sources([source])).discover("What could block deck release?", 3)[1][0])
    assert proofs[0].text == proofs[1].text
    assert proofs[0].identity != proofs[1].identity


def test_unusable_model_quote_does_not_erase_a_checked_prose_proof(tmp_path, monkeypatch):
    class BadQuote(Abstain):
        def generate(self, *_):
            return '{"ids":["not-an-id"]}', {}

    source = tmp_path / "manual.txt"
    source.write_text("Deck release needs a frame check. The frame check depends on a green card.", encoding="utf-8")
    result = run(KnowledgeStore(tmp_path / "db"), BadQuote(), "What could block deck release?",
                 source_paths=[source], depth=3, hybrid=isolate_open_path(monkeypatch))
    assert result["inference"]["status"] == "quote_selection_rejected"
    assert len(result["checked_discovery_ids"]) == 1


def test_scoped_reader_quotes_and_prose_discoveries_can_coexist(tmp_path, monkeypatch):
    import json

    class FirstQuote(Abstain):
        def generate(self, messages, *_):
            payload = json.loads(messages[-1]["content"])
            assert all("optical check" not in text for text in payload["excerpts"].values())
            return '{"ids":["E1"]}', {}

    result = run(KnowledgeStore(tmp_path), FirstQuote(), "What could block bench release in fleet notes?",
                 library=FIXTURES, depth=3, hybrid=isolate_open_path(monkeypatch))
    assert result["answer_status"] == "source_quote"
    assert result["citations"][0]["path"].endswith("fleet-notes.txt")
    assert "loading strap as an indirect prerequisite" in result["answer"]


def test_generated_phrasing_and_layout_match_reference():
    result = check(76132, 24)
    assert result["query_depth_pairs"] == 216
    assert result["derived_proofs"] > 100


def test_historical_query_cannot_display_current_prose_as_answer(tmp_path, monkeypatch):
    class NoQuote(Abstain):
        def generate(self, *_):
            pytest.fail("Historical query leaked into ordinary quote selection")

    result = run(KnowledgeStore(tmp_path), NoQuote(), "What blocked bench release yesterday in telescope manual?",
                 library=FIXTURES, depth=3, hybrid=isolate_open_path(monkeypatch))
    assert result["inference"]["prose_discovery"]["status"] == "unsupported_qualifier"
    assert not result["citations"] and not result["checked_discoveries"]


def test_need_question_uses_checked_prerequisites(tmp_path, monkeypatch):
    source = tmp_path / "manual.txt"
    source.write_text("Deck release needs a frame check. The frame check depends on a green card.", encoding="utf-8")
    result = run(KnowledgeStore(tmp_path / "db"), Abstain(), "What does deck release need?",
                 source_paths=[source], depth=3, hybrid=isolate_open_path(monkeypatch))
    assert len(result["checked_discovery_ids"]) == 1
