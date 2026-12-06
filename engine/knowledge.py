"""SQLite admission store. Markdown is a rebuildable projection."""

from contextlib import contextmanager, closing
import heapq
import json
import os
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile
from datetime import datetime, timezone

from engine.admission import Source, digest, local_path, terms
from engine.checked_discovery import Premises, parse
from engine.expansion_limits import MAX_STRESS_DEPTH


SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, query TEXT NOT NULL, topic TEXT NOT NULL,
    model TEXT NOT NULL, created TEXT NOT NULL, report TEXT NOT NULL,
    inference TEXT NOT NULL, projection_pending INTEGER NOT NULL DEFAULT 1
);
CREATE TABLE IF NOT EXISTS attempts (
    id TEXT PRIMARY KEY, query TEXT NOT NULL, model TEXT NOT NULL,
    error TEXT NOT NULL, created TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sources (
    id TEXT PRIMARY KEY, path TEXT NOT NULL, text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS excerpts (
    id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES sources(id),
    start INTEGER NOT NULL CHECK (start >= 0),
    end INTEGER NOT NULL CHECK (end > start), text TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS statements (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL CHECK (kind IN ('claim', 'concept')),
    text TEXT NOT NULL CHECK (length(text) > 0),
    status TEXT NOT NULL CHECK (status IN ('unverified', 'source_quote')),
    excerpt_id TEXT REFERENCES excerpts(id), start INTEGER, end INTEGER,
    CHECK ((status = 'unverified' AND excerpt_id IS NULL AND start IS NULL AND end IS NULL)
           OR (status = 'source_quote' AND excerpt_id IS NOT NULL AND start IS NOT NULL
               AND end IS NOT NULL AND start >= 0 AND end > start))
);
CREATE TABLE IF NOT EXISTS session_statements (
    session_id TEXT NOT NULL REFERENCES sessions(id),
    statement_id TEXT NOT NULL REFERENCES statements(id),
    position INTEGER NOT NULL,
    PRIMARY KEY (session_id, statement_id), UNIQUE (session_id, position)
);
CREATE TABLE IF NOT EXISTS relations (
    session_id TEXT NOT NULL REFERENCES sessions(id),
    source TEXT NOT NULL, target TEXT NOT NULL CHECK (source <> target),
    relation TEXT NOT NULL CHECK (relation IN (
        'supports', 'contradicts', 'refines', 'depends_on', 'is_a', 'related_to'
    )),
    status TEXT NOT NULL DEFAULT 'pending_review' CHECK (status = 'pending_review'),
    PRIMARY KEY (session_id, source, target, relation),
    FOREIGN KEY (session_id, source) REFERENCES session_statements(session_id, statement_id),
    FOREIGN KEY (session_id, target) REFERENCES session_statements(session_id, statement_id)
);
CREATE INDEX IF NOT EXISTS sessions_topic ON sessions(topic, created);
CREATE TABLE IF NOT EXISTS exploration (
    session_id TEXT NOT NULL REFERENCES sessions(id),
    child TEXT NOT NULL, parent TEXT,
    depth INTEGER NOT NULL CHECK (depth BETWEEN 1 AND 3),
    question TEXT NOT NULL,
    PRIMARY KEY (session_id, child),
    FOREIGN KEY (session_id, child) REFERENCES session_statements(session_id, statement_id),
    FOREIGN KEY (session_id, parent) REFERENCES session_statements(session_id, statement_id)
);
CREATE TABLE IF NOT EXISTS exploration_evidence (
    session_id TEXT NOT NULL, child TEXT NOT NULL,
    excerpt_id TEXT NOT NULL REFERENCES excerpts(id),
    PRIMARY KEY (session_id, child, excerpt_id),
    FOREIGN KEY (session_id, child) REFERENCES exploration(session_id, child)
);
CREATE TABLE IF NOT EXISTS exploration_assessments (
    session_id TEXT NOT NULL, child TEXT NOT NULL, excerpt_id TEXT NOT NULL,
    judgment TEXT NOT NULL CHECK (judgment IN ('supports', 'opposes')),
    score REAL NOT NULL CHECK (score >= 0 AND score <= 1),
    PRIMARY KEY (session_id, child, excerpt_id),
    FOREIGN KEY (session_id, child, excerpt_id) REFERENCES exploration_evidence(session_id, child, excerpt_id)
);
CREATE INDEX IF NOT EXISTS exploration_child ON exploration(child);
CREATE TABLE IF NOT EXISTS exploration_contributions (
    session_id TEXT NOT NULL, child TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('test_plan','hypothesis','boundary','derivation')),
    delta TEXT NOT NULL, observable_check TEXT NOT NULL,
    PRIMARY KEY (session_id, child),
    FOREIGN KEY (session_id, child) REFERENCES exploration(session_id, child)
);
CREATE INDEX IF NOT EXISTS exploration_contributions_child ON exploration_contributions(child);
CREATE TABLE IF NOT EXISTS discovery_proofs (
    session_id TEXT NOT NULL, child TEXT NOT NULL, identity TEXT NOT NULL, witness TEXT NOT NULL UNIQUE,
    scope TEXT NOT NULL, rule TEXT NOT NULL CHECK (rule IN ('requires', 'blocked')),
    chain TEXT NOT NULL, premise_ids TEXT NOT NULL,
    PRIMARY KEY (session_id, child),
    FOREIGN KEY (session_id, child) REFERENCES exploration(session_id, child)
);
CREATE INDEX IF NOT EXISTS discovery_proofs_child ON discovery_proofs(child);
CREATE INDEX IF NOT EXISTS discovery_proofs_identity ON discovery_proofs(identity);
CREATE TABLE IF NOT EXISTS discovery_inputs (
    session_id TEXT NOT NULL REFERENCES sessions(id),
    source_id TEXT NOT NULL REFERENCES sources(id),
    PRIMARY KEY (session_id, source_id)
);
"""


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            file.write(text)
            file.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


class DiscoveryAlreadySaved(RuntimeError):
    """A concurrent checked session published one of the proposed proofs."""


class KnowledgeStore:
    def __init__(self, root, *, extended=False):
        self.root = local_path(local_path(root).resolve())
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "knowledge.sqlite3"
        with closing(self.connect()) as db:
            if extended:
                row = db.execute("SELECT sql FROM sqlite_master WHERE name='exploration' AND type='table'").fetchone()
                if row and "depth BETWEEN 1 AND 3" in row["sql"]:
                    raise ValueError("Extended cascades require a new or previously extended store")
                db.executescript(SCHEMA.replace("depth BETWEEN 1 AND 3", f"depth BETWEEN 1 AND {MAX_STRESS_DEPTH}"))
            else:
                db.executescript(SCHEMA)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    @contextmanager
    def transaction(self):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    def record_failure(self, session_id, query, model, error):
        with self.transaction() as db:
            db.execute("INSERT INTO attempts VALUES (?, ?, ?, ?, ?)", (session_id, query, model, error, now()))

    def local_sources(self, limit=32):
        with closing(self.connect()) as db:
            return [Source(*row) for row in db.execute(
                """SELECT s.id, s.path, s.text FROM sources s JOIN
                   (SELECT path, MAX(rowid) AS latest FROM sources GROUP BY path ORDER BY latest DESC LIMIT ?) recent
                   ON s.rowid=recent.latest ORDER BY s.rowid DESC""", (limit,),
            )]

    def prior_hypotheses(self, query):
        wanted = terms(query)
        with closing(self.connect()) as db:
            ranked = sorted(
                ((len(wanted & terms(row[0])), row[0]) for row in db.execute(
                    """SELECT text FROM statements WHERE status='unverified' AND NOT EXISTS
                       (SELECT 1 FROM discovery_proofs WHERE child=statements.id) ORDER BY rowid DESC LIMIT 200"""
                )),
                key=lambda entry: -entry[0],
            )
        return [text for overlap, text in ranked if overlap >= 2][:3]

    def recent_memory(self, limit=384):
        with closing(self.connect()) as db:
            return [dict(row) for row in db.execute(
                """SELECT s.id, s.text, s.status,
                          (SELECT e.question FROM exploration e WHERE e.child=s.id ORDER BY e.rowid DESC LIMIT 1) AS question
                   FROM statements s WHERE NOT EXISTS (SELECT 1 FROM discovery_proofs WHERE child=s.id)
                   ORDER BY s.rowid DESC LIMIT ?""", (limit,),
            )]

    def exploration_memory(self, query, *, recent=96, relevant=288):
        """Scan local history for topical matches, independent of their age."""
        wanted = terms(query)
        with closing(self.connect()) as db:
            rows = db.execute("""SELECT s.id, s.text, s.status, e.question,
                            c.kind AS contribution_kind, c.delta, c.observable_check
                     FROM statements s LEFT JOIN exploration e ON e.rowid=(
                         SELECT rowid FROM exploration WHERE child=s.id ORDER BY rowid DESC LIMIT 1)
                     LEFT JOIN exploration_contributions c ON c.session_id=e.session_id AND c.child=e.child
                     WHERE NOT EXISTS (SELECT 1 FROM discovery_proofs WHERE child=s.id)
                     ORDER BY s.rowid DESC""")
            latest = [dict(row) for _, row in zip(range(recent), rows)]

            def candidates():
                for row in rows:
                    searchable = " ".join(filter(None, (row["text"], row["question"], row["delta"])))
                    overlap = len(wanted & terms(searchable))
                    if overlap:
                        yield overlap, dict(row)

            matches = heapq.nlargest(relevant, candidates(), key=lambda item: item[0])
        return latest + [row for _, row in matches]

    def known_discovery_witnesses(self, candidates, db=None):
        return self._known_discoveries(candidates, "witness", db)

    def known_discovery_identities(self, candidates, db=None):
        return self._known_discoveries(candidates, "identity", db)

    def _known_discoveries(self, candidates, column, db=None):
        if db is None:
            with closing(self.connect()) as connection:
                return self._known_discoveries(candidates, column, connection)
        known = set()
        for start in range(0, len(candidates), 256):
            batch = candidates[start:start + 256]
            placeholders = ",".join("?" for _ in batch)
            known.update(row[0] for row in db.execute(
                f"SELECT DISTINCT {column} FROM discovery_proofs WHERE {column} IN ({placeholders})", batch,
            ))
        return known

    def commit(self, session_id, query, topic, model, report, inference, sources, excerpts, statements, relations,
               exploration=(), checked_sources=(), checked_session=False, new_discovery_identities=(),
               prose_sources=(), prose_session=False):
        with self.transaction() as db:
            checked_by_index = {step.child: step.proof for step in exploration if step.proof is not None}
            if checked_by_index:
                if self.known_discovery_witnesses([proof.witness for proof in checked_by_index.values()], db):
                    raise DiscoveryAlreadySaved()
                if self.known_discovery_identities(new_discovery_identities, db):
                    raise DiscoveryAlreadySaved()
                if any(a in checked_by_index or b in checked_by_index for a, b, _ in relations):
                    raise ValueError("Checked discoveries cannot have model-proposed relations")
                if prose_session:
                    from engine.prose_discovery import compile_prose

                    premises = compile_prose(prose_sources)
                else:
                    premises = Premises(parse(checked_sources))
                snapshot_by_id = {source.id: source for source in sources}
                excerpt_by_id = {excerpt.id: excerpt for excerpt in excerpts}
                roots = premises.roots(query)
                for step in exploration:
                    proof = step.proof
                    if proof is None:
                        continue
                    if (not premises.verify(proof) or step.depth != proof.depth or step.leads != proof.premise_ids
                            or (proof.scope, proof.chain[0]) not in roots
                            or step.reviews or step.contribution or statements[step.child] != ("claim", proof.text, None)):
                        raise ValueError("Invalid checked discovery proof")
                    for premise_id in proof.premise_ids:
                        excerpt = premises.records[premise_id].excerpt
                        snapshot = snapshot_by_id.get(excerpt.source_id)
                        if excerpt_by_id.get(premise_id) != excerpt or snapshot is None:
                            raise ValueError("Checked discovery premise does not match the stored snapshot")
            db.execute(
                "INSERT INTO sessions(id, query, topic, model, created, report, inference) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (session_id, query, topic, model, now(), report, json.dumps(inference)),
            )
            for source in sources:
                db.execute("INSERT OR IGNORE INTO sources VALUES (?, ?, ?)", (source.id, source.path, source.text))
            if checked_session or prose_session or checked_by_index:
                for source in prose_sources if prose_session else checked_sources:
                    saved = db.execute("SELECT path, text FROM sources WHERE id=?", (source.id,)).fetchone()
                    if not saved or tuple(saved) != (source.path, source.text) or (
                        digest(source.path + "\0" + source.text) != source.id
                    ):
                        raise ValueError("Invalid checked input snapshot")
                    db.execute("INSERT INTO discovery_inputs VALUES (?, ?)", (session_id, source.id))
            source_texts = {source.id: source.text for source in sources}
            for excerpt in excerpts:
                if excerpt.source_id not in source_texts:
                    saved = db.execute("SELECT text FROM sources WHERE id=?", (excerpt.source_id,)).fetchone()
                    if saved:
                        source_texts[excerpt.source_id] = saved["text"]
                original = source_texts.get(excerpt.source_id)
                if original is None or not 0 <= excerpt.start < excerpt.end <= len(original) or (
                    original[excerpt.start:excerpt.end] != excerpt.text
                ):
                    raise ValueError("Excerpt does not match the source snapshot")
                db.execute("INSERT OR IGNORE INTO excerpts VALUES (?, ?, ?, ?, ?)",
                           (excerpt.id, excerpt.source_id, excerpt.start, excerpt.end, excerpt.text))
            for premise_id in {item for proof in checked_by_index.values() for item in proof.premise_ids}:
                hit = excerpt_by_id[premise_id]
                saved = db.execute("SELECT source_id, start, end, text FROM excerpts WHERE id=?", (hit.id,)).fetchone()
                if tuple(saved) != (hit.source_id, hit.start, hit.end, hit.text):
                    raise ValueError("Stored excerpt does not match the checked premise")
            ids = []
            for index, (kind, text, proof) in enumerate(statements):
                status = "source_quote" if proof else "unverified"
                step_proof = checked_by_index.get(index)
                statement_id = (digest("checked-discovery:" + step_proof.identity) if step_proof
                                else digest(json.dumps([kind, text, proof], ensure_ascii=False)))
                if proof:
                    excerpt_id, start, end = proof
                    saved = db.execute(
                        "SELECT e.start, e.end, s.text FROM excerpts e JOIN sources s ON s.id=e.source_id WHERE e.id=?",
                        (excerpt_id,),
                    ).fetchone()
                    if not saved or not saved["start"] <= start < end <= saved["end"] or saved["text"][start:end] != text:
                        raise ValueError("Evidence no longer matches the source snapshot")
                db.execute("INSERT OR IGNORE INTO statements VALUES (?, ?, ?, ?, ?, ?, ?)",
                           (statement_id, kind, text, status, *(proof or (None, None, None))))
                db.execute("INSERT INTO session_statements VALUES (?, ?, ?)", (session_id, statement_id, index))
                ids.append(statement_id)
            for first, second, relation in relations:
                db.execute("INSERT INTO relations(session_id, source, target, relation) VALUES (?, ?, ?, ?)",
                           (session_id, ids[first], ids[second], relation))
            for step in exploration:
                parent = ids[step.parent] if step.parent is not None else None
                db.execute("INSERT INTO exploration VALUES (?, ?, ?, ?, ?)",
                           (session_id, ids[step.child], parent, step.depth, step.question))
                if step.contribution:
                    db.execute("INSERT INTO exploration_contributions VALUES (?, ?, ?, ?, ?)",
                               (session_id, ids[step.child], *step.contribution))
                for excerpt_id in step.leads:
                    db.execute("INSERT INTO exploration_evidence VALUES (?, ?, ?)",
                               (session_id, ids[step.child], excerpt_id))
                for excerpt_id, label, score in step.reviews:
                    db.execute("INSERT INTO exploration_assessments VALUES (?, ?, ?, ?, ?)",
                               (session_id, ids[step.child], excerpt_id, label, score))
                if proof := step.proof:
                    db.execute("INSERT INTO discovery_proofs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                               (session_id, ids[step.child], proof.identity, proof.witness, proof.scope, proof.rule,
                                json.dumps(proof.chain), json.dumps(proof.premise_ids)))
        return ids

    def project(self, session_id):
        with self.transaction() as db:
            row = db.execute("SELECT id, topic, report FROM sessions WHERE id=?", (session_id,)).fetchone()
            if row is None:
                raise ValueError("Unknown session")
            session = self.root / "markdown" / "sessions" / (row["id"] + ".md")
            topic_key = digest(row["topic"])
            topic = self.root / "markdown" / "topics" / (topic_key + ".md")
            sessions = list(db.execute("SELECT id, created, report FROM sessions WHERE topic=? ORDER BY created, id",
                                       (row["topic"],)))
            atomic_write(session, row["report"])
            index = "\n".join(f"- [{item['created']}](../sessions/{item['id']}.md)" for item in reversed(sessions))
            atomic_write(topic, sessions[-1]["report"] + "\n## Session History\n\n" + index + "\n")
            db.execute("UPDATE sessions SET projection_pending=0 WHERE id=?", (session_id,))
        return {"session_markdown_path": str(session), "topic_markdown_path": str(topic)}

    def rebuild(self):
        with closing(self.connect()) as db:
            ids = [row[0] for row in db.execute("SELECT id FROM sessions ORDER BY created, id")]
        for session_id in ids:
            self.project(session_id)
        return len(ids)

    def search(self, query, limit):
        wanted = terms(query)
        with closing(self.connect()) as db:
            ranked = sorted(
                ((len(wanted & terms(row["text"])), dict(row)) for row in db.execute(
                    """SELECT a.*, s.path AS source_path,
                         EXISTS(SELECT 1 FROM discovery_proofs d WHERE d.child=a.id) AS checked_discovery,
                         (SELECT c.kind FROM exploration_contributions c
                         WHERE c.child=a.id ORDER BY c.rowid DESC LIMIT 1) AS contribution_kind FROM statements a
                       LEFT JOIN excerpts e ON a.excerpt_id=e.id LEFT JOIN sources s ON e.source_id=s.id
                       ORDER BY a.id"""
                )),
                key=lambda item: (-item[0], item[1]["status"] != "source_quote"),
            )
            selected = [row for score, row in ranked if score][:limit]
            ids = {row["id"] for row in selected}
            edges = [dict(row) for row in db.execute("SELECT * FROM relations")
                     if row["source"] in ids and row["target"] in ids]
            steps = [dict(row) for row in db.execute(
                """SELECT e.*, c.kind AS contribution_kind, c.delta, c.observable_check
                   FROM exploration e LEFT JOIN exploration_contributions c
                   ON c.session_id=e.session_id AND c.child=e.child ORDER BY e.depth""")
                     if row["child"] in ids or row["parent"] in ids]
            leads = [dict(row) for row in db.execute(
                """SELECT l.session_id, l.child, e.id AS excerpt_id, s.path AS source_path,
                          e.start, e.end, e.text AS quote, a.judgment, a.score
                   FROM exploration_evidence l JOIN excerpts e ON l.excerpt_id=e.id
                   JOIN sources s ON e.source_id=s.id LEFT JOIN exploration_assessments a ON
                   a.session_id=l.session_id AND a.child=l.child AND a.excerpt_id=l.excerpt_id"""
            ) if row["child"] in ids]
            proofs = [dict(row) for row in db.execute(
                "SELECT * FROM discovery_proofs ORDER BY rowid DESC",
            ) if row["child"] in ids]
            for proof in proofs:
                for field in ("chain", "premise_ids"):
                    proof[field] = json.loads(proof[field])
                proof["validity"] = "historical_snapshot"
        for node in selected:
            if node["status"] == "unverified":
                node["epistemic_label"] = ("source_relative_hypothesis" if node["checked_discovery"] else
                                           "proposed_test" if node["contribution_kind"] == "test_plan" else "hypothesis")
        return {"matched_nodes": selected, "pending_relations": edges,
                "exploration_links": steps, "evidence_leads": leads, "checked_discoveries": proofs}
