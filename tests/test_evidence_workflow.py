import json
import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest

from engine.admission import read_sources, retrieve, validate
from engine.bounded_inference import check_context, gpu_slot
from engine.evidence_workflow import run
from engine.knowledge import KnowledgeStore


def draft(*items, relations=()):
    return json.dumps({"proposals": list(items), "relations": list(relations)})


def proposal(text, excerpt="", quote=""):
    return {"text": text, "kind": "claim", **({"excerpt": excerpt, "quote": quote} if excerpt or quote else {})}


class Worker:
    identity = "unit-test"

    def __init__(self, raw):
        self.raw = raw
        self.calls = 0

    def generate(self, messages, schema, output_limit):
        self.calls += 1
        return self.raw, {"finish_reason": "eos", "device": "unit-test"}


def test_source_offsets_and_rebuild(tmp_path, monkeypatch):
    source = tmp_path / "source.txt"
    text = "An unrelated introduction.\r\n\r\nThe LLM predicts tokens. It uses learned patterns."
    source.write_bytes(text.encode())
    store = KnowledgeStore(tmp_path / "test-store")
    quote = "The LLM predicts tokens."
    worker = Worker('{"ids":["E1"]}')
    with monkeypatch.context() as patch:
        def unavailable(*args):
            raise OSError("projection unavailable")

        patch.setattr(store, "project", unavailable)
        result = run(store, worker, "What is an LLM?", source_paths=[source])
    assert result["committed"] and result["projection_pending"]
    citation = result["citations"][0]
    assert text[citation["start"]:citation["end"]] == citation["quote"] == quote
    with closing(store.connect()) as db:
        assert db.execute("SELECT status FROM statements").fetchone()[0] == "source_quote"
        assert db.execute("SELECT projection_pending FROM sessions").fetchone()[0] == 1
    assert store.rebuild() == 1
    assert "[S1]" in next((store.root / "markdown/sessions").glob("*.md")).read_text()
    with closing(store.connect()) as db:
        assert db.execute("SELECT projection_pending FROM sessions").fetchone()[0] == 0


@pytest.mark.parametrize("item", [
    proposal("Invented quote.", "E1", "Invented quote."),
    proposal("The LLM predicts tokens.", "E9", "The LLM predicts tokens."),
    proposal("The LLM predicts tokens.", "E1", "predicts tokens."),
    proposal("predicts tokens.", "E1", "predicts tokens."),
    proposal("The LLM predicts tokens."),
])
def test_unattributable_proposals_never_publish(tmp_path, item):
    source = tmp_path / "source.txt"
    source.write_text("The LLM predicts tokens.", encoding="utf-8")
    store = KnowledgeStore(tmp_path / "store")
    result = run(store, Worker(draft(item)), "What is an LLM?", source_paths=[source])
    assert result["status"] == "rejected" and not result["committed"]
    with closing(store.connect()) as db:
        for table in ("sessions", "statements", "sources", "excerpts", "relations"):
            assert db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM attempts").fetchone()[0] == 1


def test_no_matches_skips_inference(tmp_path):
    source = tmp_path / "note.txt"
    source.write_text("Neural networks have layers.", encoding="utf-8")
    worker = Worker("")
    result = run(KnowledgeStore(tmp_path / "store"), worker, "Who won the chess match?", source_paths=[source])
    assert result["status"] == "insufficient" and worker.calls == 0
    assert result["citations"] == []


@pytest.mark.parametrize("selection", ['{"ids":["E2"]}', '{"ids":["E1","E1"]}', '{"ids":["E1"],"proof":"invented"}'])
def test_source_selection_rejects_bad_ids(tmp_path, selection):
    source = tmp_path / "source.txt"
    source.write_text("Backup is optional.", encoding="utf-8")
    result = run(KnowledgeStore(tmp_path / "store"), Worker(selection), "Backup", source_paths=[source])
    assert result["status"] == "rejected" and not result["committed"]


def test_pending_contradiction_and_unverified_statements(tmp_path):
    first, second = proposal("Backup is optional."), proposal("Backup is required.")
    worker = Worker(draft(first, second, relations=[dict(source=1, target=2, relation="contradicts")]))
    store = KnowledgeStore(tmp_path / "store")
    result = run(store, worker, "Does the service require backup?")
    assert result["pending_relation_count"] == 1 and result["contradiction_count"] == 0
    result = store.search("backup", 5)
    assert {node["status"] for node in result["matched_nodes"]} == {"unverified"}
    assert result["pending_relations"][0]["status"] == "pending_review"


@pytest.mark.parametrize("edge", [
    dict(source=1, target=2, relation="refutes"),
    dict(source=1, target=1, relation="supports"),
    dict(source=1, target=3, relation="supports"),
    dict(source=True, target=2, relation="supports"),
])
def test_relation_validation(edge):
    with pytest.raises(ValueError):
        validate(draft(proposal("First."), proposal("Second."), relations=[edge]))


def test_transaction_rolls_back_if_database_rejects_relation(tmp_path):
    store = KnowledgeStore(tmp_path)
    with pytest.raises(sqlite3.IntegrityError):
        store.commit("id", "query", "topic", "test", "note", {}, [], [],
                     [("claim", "A", None), ("claim", "B", None)], [(0, 1, "refutes")])
    with closing(store.connect()) as db:
        assert db.execute("SELECT count(*) FROM sessions").fetchone()[0] == 0
        assert db.execute("SELECT count(*) FROM statements").fetchone()[0] == 0


def test_input_limits_and_lexical_abstention(tmp_path):
    source = tmp_path / "note.txt"
    source.write_text("First paragraph on transformers.\n\nSecond paragraph on mice.", encoding="utf-8")
    sources = read_sources([source, source])
    assert len(sources) == 1
    [hit] = retrieve("Transformers", sources)
    assert hit.text == "First paragraph on transformers."
    assert not retrieve("cars", sources)
    check_context(3072, 768)
    with pytest.raises(ValueError):
        check_context(3073, 384)
    with pytest.raises(ValueError):
        check_context(100, 769)


def test_cli_read_path_does_not_import_models(tmp_path, monkeypatch, capsys):
    from interface.cli import main

    monkeypatch.setitem(sys.modules, "engine.bounded_inference", None)
    monkeypatch.setattr(sys, "argv", ["cli", "backup", "--mode", "3", "--store", str(tmp_path), "--json"])
    main()
    assert json.loads(capsys.readouterr().out)["matched_nodes"] == []


def test_gpu_slot_excludes_another_process(monkeypatch, tmp_path):
    import engine.bounded_inference

    monkeypatch.setattr(engine.bounded_inference, "gettempdir", lambda: str(tmp_path))
    command = [
        sys.executable, "-c",
        "import sys; import engine.bounded_inference as worker; "
        "worker.gettempdir = lambda: sys.argv[1];\n"
        "with worker.gpu_slot(): pass",
        str(tmp_path),
    ]
    with gpu_slot():
        busy = subprocess.run(command, capture_output=True, timeout=15)
    assert busy.returncode != 0 and b"session is using the GPU" in busy.stderr
    subprocess.run(command, check=True, timeout=15)
