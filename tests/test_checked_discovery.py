from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from engine.admission import read_library, read_sources
from engine.checked_discovery import HEADER, Premises, parse
from engine.evidence_workflow import run
from engine.exploration import Step
from engine.knowledge import KnowledgeStore
from research.discovery_benchmark import CASES, assess


FIXTURES = Path(__file__).resolve().parents[1] / "research/fixtures/discovery"


class AbstainingWriter:
    identity = "abstaining writer"

    def generate(self, *_):
        return '{"ids":[]}', {}


def no_model_branches(monkeypatch):
    import engine.hybrid_exploration

    monkeypatch.setattr(engine.hybrid_exploration, "explore_hybrid", lambda *_a, **_kw: ([], []))
    scout = SimpleNamespace(identity="scout", slots=1)
    curator = SimpleNamespace(contributions=True, encoder=scout, judge=scout)
    return lambda _: (scout, curator)


def write_records(path, *lines):
    path.write_bytes(("\r\n".join((HEADER, "Scope: Mesa lab", *lines)) + "\r\n").encode())
    return path


def test_fresh_corpus_all_expected_and_negative_controls(tmp_path, monkeypatch):
    store = KnowledgeStore(tmp_path)
    hybrid = no_model_branches(monkeypatch)
    for pass_num in (1, 2):
        for query, expected in CASES:
            result = run(store, AbstainingWriter(), query, depth=3, library=FIXTURES, hybrid=hybrid)
            score = assess(store, result, expected if pass_num == 1 else set())
            assert result["committed"] and not any(
                score[field] for field in ("missing", "unexpected", "broken_proofs", "invalid_inputs")
            )
            assert len(result["checked_discovery_ids"]) == len(score["found"])
            assert result["hypothesis_ids"] == result["checked_discovery_ids"]
            assert len(result["checked_discoveries"]) == len(expected)
            assert result["answer_status"] == ("source_relative_hypothesis" if expected else "insufficient")
            assert not result["citations"]
            if expected:
                assert "Source-Relative Hypotheses" in result["report"]
                assert ("rechecked, not saved again" in result["report"]) == (pass_num == 2)
    search = store.search("Dispatch in Atlas workshop", 20)
    checked = [item for item in search["matched_nodes"] if item["checked_discovery"]]
    assert checked and {item["epistemic_label"] for item in checked} == {"source_relative_hypothesis"}
    assert all(item["status"] == "unverified" for item in checked)
    assert {item["validity"] for item in search["checked_discoveries"]} == {"historical_snapshot"}
    assert {item["id"] for item in checked}.isdisjoint(
        row["id"] for row in store.exploration_memory("Dispatch Atlas")
    )


def test_corrupt_marked_file_stops_discovery_instead_of_ignoring_conflict(tmp_path, monkeypatch):
    write_records(tmp_path / "positive.txt", "Intake requires Ticket.", "Ticket requires Seal.")
    write_records(tmp_path / "malformed.txt", "Intake does not require Seal")
    store = KnowledgeStore(tmp_path / "store")
    result = run(store, AbstainingWriter(), "What does Intake require?", depth=3, library=tmp_path,
                 hybrid=no_model_branches(monkeypatch))
    assert result["inference"]["checked_discovery"]["status"] == "invalid_records"
    assert not result["checked_discovery_ids"]
    assert "cannot proceed" not in result["answer"]


def test_explicit_sources_limit_inference_and_historic_snapshots_do_not_seed(tmp_path, monkeypatch):
    main = write_records(tmp_path / "main.txt", "Intake requires Ticket.")
    later = write_records(tmp_path / "later.txt", "Ticket requires Seal.", "Seal is unavailable.")
    store = KnowledgeStore(tmp_path / "store")
    hybrid = no_model_branches(monkeypatch)
    args = {"depth": 3, "library": tmp_path, "hybrid": hybrid}
    q = "What could block Intake in Mesa lab?"
    result = run(store, AbstainingWriter(), q, source_paths=[main], **args)
    assert result["checked_discovery_ids"] == []
    initial = run(store, AbstainingWriter(), q, **args)
    assert len(initial["checked_discovery_ids"]) == 2
    with closing(store.connect()) as db:
        assert db.execute("SELECT COUNT(*) FROM sources").fetchone()[0] == 2
    later.unlink()
    result = run(store, AbstainingWriter(), q, **args)
    assert result["checked_discovery_ids"] == []
    assert "cannot proceed" not in result["report"]
    assert initial["checked_discovery_ids"] and Path(initial["session_markdown_path"]).is_file()


def test_new_source_can_extend_reused_chain_without_duplicate(tmp_path, monkeypatch):
    write_records(tmp_path / "chain.txt", "Intake requires Ticket.", "Ticket requires Seal.")
    store = KnowledgeStore(tmp_path / "store")
    args = {"depth": 3, "library": tmp_path, "hybrid": no_model_branches(monkeypatch)}
    question = "What could block Intake in Mesa lab?"
    first = run(store, AbstainingWriter(), question, **args)
    assert len(first["checked_discovery_ids"]) == 1
    outage = write_records(tmp_path / "status.txt", "Seal is unavailable.")
    second = run(store, AbstainingWriter(), question, **args)
    assert len(second["checked_discovery_ids"]) == 1
    assert [(row["rule"], row["depth"], row["reused"]) for row in second["checked_discoveries"]] == [
        ("requires", 1, True), ("blocked", 2, False),
    ]
    write_records(outage, "Seal is available.")
    third = run(store, AbstainingWriter(), question, **args)
    assert third["checked_discovery_ids"] == []
    assert [(row["rule"], row["reused"]) for row in third["checked_discoveries"]] == [("requires", True)]


def test_proof_tampering_rolls_back_whole_commit(tmp_path):
    local = write_records(tmp_path / "source.txt", "Intake requires Ticket.", "Ticket requires Seal.")
    sources = read_sources([local])
    premises = Premises(parse(sources))
    original = premises.discover("What does Intake require?", 3)[1][0]
    excerpts = [premises.records[item].excerpt for item in original.premise_ids]
    assert all(sources[0].text[hit.start:hit.end] == hit.text for hit in excerpts)
    forged = replace(original, premise_ids=tuple(reversed(original.premise_ids)))
    store = KnowledgeStore(tmp_path / "store")
    with pytest.raises(ValueError, match="Invalid checked discovery proof"):
        store.commit("id", "What does Intake require?", "Intake", "test", "", {}, sources, excerpts,
                     [("claim", original.text, None)], [],
                     [Step(0, None, 1, "What does Intake require?", forged.premise_ids, proof=forged)], sources)
    with closing(store.connect()) as db:
        for table in ("sessions", "statements", "sources", "excerpts", "discovery_proofs"):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0


def test_depth_budget_and_proof_chain():
    premises = Premises(parse(read_library(FIXTURES)))
    query = "What could block Dispatch in Atlas workshop?"
    assert set(premises.discover(query, 1)) == {1}
    assert set(premises.discover(query, 2)) == {1, 2}
    assert set(premises.discover(query, 8)) == {1, 2, 3}
    proof = next(item for item in premises.discover(query, 3)[3] if item.rule == "blocked")
    assert proof.chain == ("dispatch", "packing", "inspection", "badge")
    assert not premises.verify(replace(proof, scope="birch workshop"))
    assert not premises.verify(replace(proof, depth=2))
    assert not premises.discover("What could block Packing in Cedar workshop?", 3)
    assert not premises.discover("What could block Intake?", 3)


def test_critical_hold_bypasses_proof_engine(tmp_path, monkeypatch):
    store = KnowledgeStore(tmp_path)
    result = run(store, AbstainingWriter(), CASES[0][0], depth=3, library=FIXTURES,
                 hybrid=no_model_branches(monkeypatch), critical=True)
    assert not result["committed"] and result["status"] == "human_review_required"
