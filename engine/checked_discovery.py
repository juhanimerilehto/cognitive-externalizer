"""Bounded forward chaining over explicit local prerequisite records."""

from collections import defaultdict
from dataclasses import dataclass
import json
import re

from engine.admission import Excerpt, digest


HEADER = "# Checked prerequisites v1"
NAME = r"[A-Za-z][A-Za-z0-9 -]{0,62}"
SCOPE = re.compile(rf"Scope: ({NAME})")
EDGE = re.compile(rf"({NAME}?) (requires|does not require) ({NAME})\.")
STATE = re.compile(rf"({NAME}?) is (available|unavailable)\.")
MAX_RECORDS = 512
MAX_PER_LEVEL = 4
MAX_TRAVERSALS = 4096
MAX_CHECKED_DEPTH = 3
DISCOVERY_QUERY = re.compile(r"\b(?:requir\w*|prerequisites?|depend\w*|needs?|block\w*|prevent\w*|unavailable)\b")
SCOPE_SUFFIX = re.compile(r"\b(?:in|under)\s+([^?!.;,]+)\s*[?!.]*$")
UNSUPPORTED_QUALIFIER = re.compile(r"\b(?:if|unless|assuming|suppose|what-if|as of|yesterday|tomorrow|last year|next year)\b")


def key(text):
    return " ".join(text.casefold().split())


def contains(text, name):
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text) is not None


def marked(source):
    return source.text.partition("\n")[0].strip() == HEADER


@dataclass(frozen=True)
class Record:
    scope: str
    subject: str
    relation: str
    target: str
    excerpt: Excerpt


@dataclass(frozen=True)
class Deduction:
    scope: str
    chain: tuple[str, ...]
    rule: str
    depth: int
    premise_ids: tuple[str, ...]
    namespace: str = ""

    @property
    def text(self):
        if self.rule == "requires":
            return f"In {self.scope}, {self.chain[0]} requires {self.chain[-1]} as an indirect prerequisite."
        return f"In {self.scope}, {self.chain[0]} cannot proceed while {self.chain[-1]} is unavailable."

    @property
    def identity(self):
        return digest(json.dumps([self.namespace or self.scope, self.chain[0], self.rule, self.chain[-1]]))

    @property
    def witness(self):
        return digest(json.dumps([self.identity, self.chain, self.premise_ids]))


@dataclass(frozen=True)
class CheckedResult:
    proof: Deduction
    status: str


def parse(sources):
    records = []
    for source in sorted(sources, key=lambda source: source.path):
        if not marked(source):
            continue
        lines = source.text.splitlines(keepends=True)
        scope, current, offset = None, [], 0
        for i, raw in enumerate(lines):
            line = raw.rstrip("\r\n")
            if i and line:
                if match := SCOPE.fullmatch(line):
                    if scope is not None:
                        raise ValueError(f"Duplicate scope in {source.path}, line {i + 1}")
                    scope = key(match[1])
                elif scope is not None and (match := EDGE.fullmatch(line) or STATE.fullmatch(line)):
                    begin, end = offset, offset + len(line)
                    hit = Excerpt(digest(f"{source.id}:{begin}:{end}"), source.id, begin, end, line)
                    current.append(Record(scope, key(match[1]), match[2], key(match[3]) if match.lastindex == 3 else "", hit))
                else:
                    raise ValueError(f"Malformed checked prerequisite record in {source.path}, line {i + 1}")
            offset += len(raw)
        else:
            if not current:
                raise ValueError(f"No valid prerequisite records in {source.path}")
            records.extend(current)
        if len(records) > MAX_RECORDS:
            raise ValueError(f"Checked discovery supports at most {MAX_RECORDS} prerequisite records")
    return records


class Premises:
    def __init__(self, records, *, observed_entities=(), namespaces=None):
        self.records = {row.excerpt.id: row for row in records}
        self.entities = {(row.scope, name) for row in records for name in (row.subject, row.target) if name}
        self.entities.update(observed_entities)
        self.scopes = {scope for scope, _ in self.entities}
        self.namespaces = namespaces or {}
        positive, negative, availability = {}, set(), defaultdict(dict)
        for row in records:
            edge = (row.scope, row.subject, row.target)
            if row.relation == "requires":
                positive.setdefault(edge, row)
            elif row.relation == "does not require":
                negative.add(edge)
            else:
                availability[(row.scope, row.subject)].setdefault(row.relation, row)
        self.edges = {edge: row for edge, row in positive.items() if edge not in negative and edge[1] != edge[2]}
        self.denied = negative
        self.direct = set(positive)
        self.availability = availability
        self.adjacency = defaultdict(list)
        for (scope, subject, target) in sorted(self.edges):
            self.adjacency[(scope, subject)].append(target)

    def matching_scopes(self, query):
        prompt = key(query)
        if match := SCOPE_SUFFIX.search(prompt):
            scope = match[1].strip()
            return {scope} if scope in self.scopes else set()
        scopes = {scope for scope in self.scopes if contains(prompt, scope)}
        return {scope for scope in scopes if not any(scope != other and contains(other, scope) for other in scopes)}

    def handles(self, query):
        prompt = key(query)
        return bool(DISCOVERY_QUERY.search(prompt) and (
            self.matching_scopes(query) or any(contains(prompt, name) for _, name in self.entities)
        ))

    def roots(self, query):
        prompt = key(query)
        if UNSUPPORTED_QUALIFIER.search(prompt):
            return []
        mentioned_scopes = self.matching_scopes(query)
        if not mentioned_scopes and SCOPE_SUFFIX.search(prompt):
            return []
        found = {(scope, name) for scope, name in self.entities
                 if (not mentioned_scopes or scope in mentioned_scopes) and contains(prompt, name)}
        if not mentioned_scopes and len({scope for scope, _ in found}) > 1:
            return []
        return [pair for pair in sorted(found) if pair in self.adjacency and not any(
            pair[0] == scope and len(other) > len(pair[1]) and contains(other, pair[1]) for scope, other in found
        )][:2]

    def verify(self, proof):
        scope, chain = proof.scope, proof.chain
        if proof.namespace != self.namespaces.get(scope, ""):
            return False
        if not 1 <= proof.depth <= MAX_CHECKED_DEPTH or not 2 <= len(chain) <= MAX_CHECKED_DEPTH + 2:
            return False
        if len(set(chain)) != len(chain):
            return False
        edges = [(scope, a, b) for a, b in zip(chain, chain[1:])]
        if any(edge not in self.edges for edge in edges):
            return False
        records = [self.records.get(item) for item in proof.premise_ids]
        if any(row is None for row in records):
            return False
        if proof.rule == "requires":
            if len(chain) < 3 or proof.depth != len(chain) - 2 or (scope, chain[0], chain[-1]) in self.direct | self.denied:
                return False
        elif proof.rule == "blocked":
            if proof.depth != len(chain) - 1 or len(records) != len(chain):
                return False
            state = self.availability.get((scope, chain[-1]), {})
            if set(state) != {"unavailable"} or records[-1].relation != "unavailable" or (
                records[-1].scope, records[-1].subject
            ) != (scope, chain[-1]):
                return False
            if any("available" in self.availability.get((scope, part), {}) for part in chain[:-1]):
                return False
            records = records[:-1]
        else:
            return False
        if len(records) != len(edges) or any(row.relation != "requires" or (row.scope, row.subject, row.target) != edge
                                             for row, edge in zip(records, edges)):
            return False
        return not any((scope, a, b) in self.denied for i, a in enumerate(chain) for b in chain[i + 1:])

    def discover(self, query, depth):
        return self.scan(query, depth)[0]

    def scan(self, query, depth):
        level_records = defaultdict(list)
        seen = set()
        paths = [(scope, (root,), ()) for scope, root in self.roots(query)]
        inspected = 0
        depth = min(depth, MAX_CHECKED_DEPTH)
        for length in range(1, depth + 2) if depth else ():
            following = []
            for scope, chain, ids in paths:
                for target in self.adjacency[(scope, chain[-1])]:
                    inspected += 1
                    if inspected > MAX_TRAVERSALS:
                        return level_records, True
                    if target in chain or any((scope, node, target) in self.denied for node in chain):
                        continue
                    route = (*chain, target)
                    refs = (*ids, self.edges[scope, chain[-1], target].excerpt.id)
                    following.append((scope, route, refs))
                    blocked = self.availability.get((scope, target), {}).get("unavailable")
                    namespace = self.namespaces.get(scope, "")
                    candidates = [Deduction(scope, route, "requires", length - 1, refs, namespace)]
                    if blocked:
                        candidates.append(Deduction(scope, route, "blocked", length, (*refs, blocked.excerpt.id), namespace))
                    for proof in candidates:
                        if 1 <= proof.depth <= depth and proof.identity not in seen and self.verify(proof):
                            seen.add(proof.identity)
                            level_records[proof.depth].append(proof)
            paths = following
            if not paths:
                break
        return level_records, False


def append_discoveries(store, query, premises, depth, statements, excerpts, steps):
    from engine.exploration import Step

    levels, limited = premises.scan(query, depth)
    if not levels:
        return {"status": "scan_limited" if limited else "no_consequences", "admitted": 0, "scan_limited": limited}, []
    known = store.known_discovery_witnesses([proof.witness for level in levels.values() for proof in level])
    known_identities = store.known_discovery_identities([proof.identity for level in levels.values() for proof in level])

    def publication_status(proof):
        if proof.witness in known:
            return "reused"
        return "refreshed" if proof.identity in known_identities else "new"

    parents = {}
    seen_excerpts = {proof[0]: i for i, (_, _, proof) in enumerate(statements) if proof}
    admitted = 0
    refreshed = 0
    deferred = 0
    displayed = []
    for level, candidates in sorted(levels.items()):
        fresh = [proof for proof in candidates if proof.witness not in known]
        deferred += max(0, len(fresh) - MAX_PER_LEVEL)
        priority = {"new": 0, "refreshed": 1, "reused": 2}
        ordered = sorted(candidates, key=lambda proof: (priority[publication_status(proof)], proof.rule != "blocked"))
        for proof in ordered[:MAX_PER_LEVEL]:
            status = publication_status(proof)
            displayed.append(CheckedResult(proof, status))
            for premise_id in proof.premise_ids:
                excerpts[premise_id] = premises.records[premise_id].excerpt
            if status == "reused":
                continue
            prefix = proof.chain[:-1] if proof.rule == "requires" else proof.chain
            parent = (seen_excerpts.get(proof.premise_ids[0]) if level == 1
                      else parents.get((proof.scope, prefix)))
            index = len(statements)
            statements.append(("claim", proof.text, None))
            question = (f"What does {proof.chain[0]} indirectly require in {proof.scope}?"
                        if proof.rule == "requires" else f"What can block {proof.chain[0]} in {proof.scope}?")
            steps.append(Step(index, parent, level, question, proof.premise_ids, proof=proof))
            if proof.rule == "requires":
                parents[proof.scope, proof.chain] = index
            admitted += status == "new"
            refreshed += status == "refreshed"
    return {"status": "complete", "admitted": admitted, "refreshed": refreshed,
            "reused": len(displayed) - admitted - refreshed,
            "deferred_new": deferred, "scan_limited": limited}, displayed
