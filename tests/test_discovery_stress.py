from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier, Lock

import pytest

from engine.admission import read_sources
from engine.checked_discovery import HEADER, Premises, parse
from engine.evidence_workflow import run
from engine.exploration import Step
from engine.knowledge import KnowledgeStore
from research.discovery_stress import check
from tests.test_checked_discovery import write_records


QUESTION = "What could block Intake in Mesa lab?"


class NoModels:
    identity = "checked only"

    def generate(self, *_):
        raise AssertionError("Checked query used the model")


def no_hybrid(_):
    raise AssertionError("Checked query initialized the hybrid runtime")


def checked(store, corpus, query=QUESTION):
    return run(store, NoModels(), query, library=corpus, depth=3, hybrid=no_hybrid)


def test_reference_corpus():
    result = check(seed=22376, trials=36)
    assert result["query_depth_pairs"] == 324
    assert result["derived_proofs"] > 100


def test_repeated_wide_search_drains_new_work_and_preserves_depth(tmp_path):
    write_records(tmp_path / "wide.txt", "Intake requires Ticket.",
                  *(f"Ticket requires Locker {i}." for i in range(11)),
                  "Locker 6 is unavailable.", "Locker 6 requires Seal.")
    store = KnowledgeStore(tmp_path / "db")
    sessions = [checked(store, tmp_path) for _ in range(5)]
    assert [row["inference"]["checked_discovery"]["deferred_new"] for row in sessions] == [7, 3, 0, 0, 0]
    assert [len(row["checked_discovery_ids"]) for row in sessions] == [6, 4, 3, 0, 0]
    assert sessions[0]["cascade"]["reached_depth"] == 2
    assert sessions[-1]["cascade"]["reached_depth"] == 2
    assert sessions[-1]["checked_discoveries"][4]["rule"] == "blocked"
    assert sum(len(row["checked_discovery_ids"]) for row in sessions) == 13
    with closing(store.connect()) as db:
        assert db.execute("SELECT count(*) FROM discovery_proofs").fetchone()[0] == 13
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_concurrent_replays_reuse_one_publication(tmp_path, monkeypatch):
    write_records(tmp_path / "chain.txt", "Intake requires Ticket.", "Ticket requires Seal.")
    store = KnowledgeStore(tmp_path / "db")
    first_lookups = [0]
    barrier = Barrier(4)
    lock = Lock()
    real_lookup = store.known_discovery_witnesses

    def synchronize(candidates, db=None):
        result = real_lookup(candidates, db)
        if db is None:
            with lock:
                first_lookups[0] += 1
                initial = first_lookups[0] <= 4
            if initial:
                barrier.wait(timeout=10)
        return result

    monkeypatch.setattr(store, "known_discovery_witnesses", synchronize)
    with ThreadPoolExecutor(max_workers=4) as pool:
        sessions = list(pool.map(lambda _: checked(store, tmp_path), range(4)))
    assert sum(len(row["checked_discovery_ids"]) for row in sessions) == 1
    assert sum(row["inference"]["checked_discovery"]["reused"] for row in sessions) == 3
    assert len({row["session_id"] for row in sessions}) == 4
    assert not any(row["projection_pending"] for row in sessions)


def test_query_qualifiers_and_budget_exhaustion_are_not_factual_answers(tmp_path, monkeypatch):
    write_records(tmp_path / "chain.txt", "Intake requires Ticket.", "Ticket requires Seal.", "Seal is unavailable.")
    store = KnowledgeStore(tmp_path / "db")
    for q in ("What would block Intake if Seal is available in Mesa lab?",
              "What blocked Intake yesterday in Mesa lab?"):
        r = checked(store, tmp_path, q)
        assert r["inference"]["checked_discovery"]["status"] == "unsupported_qualifier"
        assert not r["checked_discovery_ids"]
    monkeypatch.setattr("engine.checked_discovery.MAX_TRAVERSALS", 1)
    r = checked(store, tmp_path)
    assert r["inference"]["checked_discovery"]["scan_limited"]
    assert not r["checked_discovery_ids"]


def test_current_and_conflicting_inputs_are_auditable(tmp_path):
    write_records(tmp_path / "chain.txt", "Intake requires Ticket.", "Ticket requires Seal.", "Seal is unavailable.")
    counter = write_records(tmp_path / "counter.txt", "Seal is available.")
    store = KnowledgeStore(tmp_path / "db")
    first = checked(store, tmp_path)
    assert [proof["rule"] for proof in first["checked_discoveries"]] == ["requires"]
    counter.unlink()
    second = checked(store, tmp_path)
    assert [proof["rule"] for proof in second["checked_discoveries"]] == ["requires", "blocked"]
    with closing(store.connect()) as db:
        row = db.execute("""SELECT count(*) FROM discovery_inputs i JOIN sources s ON s.id=i.source_id
                            WHERE i.session_id=? AND s.path=? AND s.text LIKE '%Seal is available.%'""",
                         (first["session_id"], str(counter))).fetchone()
        assert row[0] == 1
        assert db.execute("SELECT count(*) FROM discovery_inputs WHERE session_id=?",
                          (second["session_id"],)).fetchone()[0] == 1


def test_same_name_in_other_scope_as_target_is_still_ambiguous(tmp_path):
    write_records(tmp_path / "chain.txt", "Intake requires Ticket.", "Ticket requires Seal.")
    (tmp_path / "elsewhere.txt").write_text(f"{HEADER}\nScope: Valley lab\nRun requires Intake.\n", encoding="utf-8")
    store = KnowledgeStore(tmp_path / "db")
    assert not checked(store, tmp_path, "What could block Intake?")["checked_discovery_ids"]
    assert not checked(store, tmp_path, "What could block Seal?")["checked_discovery_ids"]
    assert len(checked(store, tmp_path)["checked_discovery_ids"]) == 1


def test_updated_witness_does_not_count_as_new_knowledge(tmp_path):
    source = write_records(tmp_path / "chain.txt", "Intake requires Ticket.", "Ticket requires Seal.")
    store = KnowledgeStore(tmp_path / "db")
    first = checked(store, tmp_path)
    write_records(source, "Ticket requires Seal.", "Intake requires Ticket.")
    second = checked(store, tmp_path)
    assert second["checked_discovery_ids"] == second["hypothesis_ids"] == []
    assert second["refreshed_discovery_ids"] == first["checked_discovery_ids"]
    assert second["checked_discoveries"][0]["status"] == "refreshed"
    with closing(store.connect()) as db:
        assert db.execute("SELECT COUNT(*) FROM statements").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM discovery_proofs").fetchone()[0] == 2


def test_concurrent_distinct_witnesses_save_only_one_new_conclusion(tmp_path, monkeypatch):
    a = write_records(tmp_path / "source-a.txt", "Intake requires Ticket.", "Ticket requires Seal.")
    b = write_records(tmp_path / "source-b.txt", "Intake requires Ticket.", "Ticket requires Seal.")
    store = KnowledgeStore(tmp_path / "db")
    barrier = Barrier(2)
    real_lookup = store.known_discovery_identities

    def synchronize(candidates, db=None):
        result = real_lookup(candidates, db)
        if db is None and not result:
            barrier.wait(timeout=10)
        return result

    monkeypatch.setattr(store, "known_discovery_identities", synchronize)
    with ThreadPoolExecutor(max_workers=2) as pool:
        sessions = list(pool.map(lambda p: run(store, NoModels(), QUESTION, source_paths=[p], depth=3,
                                               hybrid=no_hybrid), [a, b]))
    assert sum(len(row["checked_discovery_ids"]) for row in sessions) == 1
    assert sum(len(row["refreshed_discovery_ids"]) for row in sessions) == 1
    assert {row["model"] for row in sessions} == {"checked-prerequisites/v1"}


def test_existing_excerpt_collision_fails_closed(tmp_path):
    file = write_records(tmp_path / "chain.txt", "Intake requires Ticket.", "Ticket requires Seal.")
    sources = read_sources([file])
    premises = Premises(parse(sources))
    proof = premises.discover(QUESTION, 3)[1][0]
    leads = [premises.records[item].excerpt for item in proof.premise_ids]
    store = KnowledgeStore(tmp_path / "db")
    with store.transaction() as db:
        source = sources[0]
        db.execute("INSERT INTO sources VALUES (?, ?, ?)", (source.id, source.path, source.text))
        hit = leads[0]
        db.execute("INSERT INTO excerpts VALUES (?, ?, ?, ?, ?)",
                   (hit.id, hit.source_id, hit.start, hit.end, "Incorrect existing quote."))
    with pytest.raises(ValueError, match="Stored excerpt"):
        store.commit("id", QUESTION, "topic", "test", "", {}, sources, leads, [("claim", proof.text, None)], [],
                     [Step(0, None, proof.depth, QUESTION, proof.premise_ids, proof=proof)], sources)
    with closing(store.connect()) as db:
        assert db.execute("SELECT count(*) FROM sessions").fetchone()[0] == 0
