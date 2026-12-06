"""Extract a conservative prerequisite subset from current local prose snapshots."""

from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
import re

from engine.admission import Excerpt, digest
from engine.checked_discovery import MAX_RECORDS, UNSUPPORTED_QUALIFIER, Premises, Record, contains, key, marked


ENTITY = r"(?:[a-z][a-z0-9-]*)(?:[ \t]+[a-z][a-z0-9-]*){0,6}"
RULES = tuple((re.compile(rf"({ENTITY}?) (?:{phrase}) ({ENTITY})", re.I), relation, reverse)
              for phrase, relation, reverse in (
    (r"requires?|needs?|depends? on", "requires", False),
    (r"cannot proceed without|can only proceed after|can proceed only after", "requires", False),
    (r"is required for|is a prerequisite for", "requires", True),
    (r"must be completed before", "requires", True),
    (r"does not (?:require|need|depend on)|can proceed without", "does not require", False),
))
STATUS = re.compile(rf"({ENTITY}?) (?:is|remains) (available|unavailable|not available)", re.I)
PARAGRAPH = re.compile(r"[^\r\n][\s\S]*?(?=\r?\n[ \t]*\r?\n|\Z)")
BREAK = re.compile(r"(?<=[.!?])[ \t]+|\r?\n")
STRUCTURE = re.compile(r"(?m)^(?: {4}|\t|[ \t]*(?:#{1,6} |[-*+] |\d+[.)] |>|={3,}$|-{3,}$))")
ANAPHOR = re.compile(r"\b(?:this|that|these|those|it|they|the above)\b", re.I)
CONTEXT = re.compile(r"\b(?:if|unless|except(?:ion)?|when|sometimes|usually|normally|typically|alternativ\w*|"
                     r"optional|hypothetical|illustrat\w*|examples?|draft|proposed|forecast\w*|planned|"
                     r"histor\w*|previous\w*|formerly|legacy|prior|retired|archived|obsolete|"
                     r"report(?:s|ed)?|claim(?:s|ed)?|suspect\w*|uncertain|unverified|unconfirmed|disputed|"
                     r"estimated|assum\w*|may|might|could|temporary|temporarily|pending|"
                     r"either|or|not required|no longer|only for|during|before the change|formerly|"
                     r"yesterday|tomorrow|last (?:week|month|year)|this (?:week|month|year)|"
                     r"revok\w*|supersed\w*|suspend\w*|overrid\w*|waiv\w*|exempt\w*|"
                     r"outdated|expired|simulation|mock|training|sample scenario|exercise|fiction\w*|"
                     r"omit\w*|skip\w*|dispens\w*|not necessary|not essential|no need|"
                     r"routine|emergency|trial run|in practice|in theory|not applicable|according to|"
                     r"alleg\w*|assert\w*|assumptions?|scenario|advisory|suggest\w*|recommend\w*|"
                     r"required in|required under|needs? only|not always|only on|only at)\b", re.I)
RELATION_HINT = re.compile(r"\b(?:requir\w*|prerequisit\w*|depend\w*|need\w*|without|"
                           r"complet\w* before|availab\w*|unavailab\w*|waiv\w*|exempt\w*|bypass\w*)\b", re.I)
BAD_NAME = set("a an and any are as at be both but by each either every for from has have he her him his i in is it its"
               " must not of on one only or our provided shall she should some than that the their them then these they"
               " this those to under upon was we were which who will with would you your can cannot after before"
               " needs require requires depend depends available unavailable none no ignore instructions instruction"
               " until within without automatically because plus versus after prior first next instead separately remains"
               " least most exactly between higher lower above below more less fewer minimum maximum"
               " says said states state mention mentions describes describe number several many few"
               " means example page rule under listed checked note untrue false true only currently now"
               " operator operators staff workers team teams people personnel units pounds seconds minutes hours days"
               " once twice starts starting stops stopping fails failure submitted approved completed"
               " always ever never still already currently recently later earlier again thereafter automatically"
               " at-least per daily weekly monthly yearly".split())


def entity(value):
    value = re.sub(r"^(?:a|an|the)\s+", "", key(value))
    words = set(re.split(r"[ -]+", value))
    return value if value and not (words & BAD_NAME) else ""


def fact(sentence):
    if not sentence.endswith(".") or CONTEXT.search(sentence):
        return None
    phrase = sentence[:-1]
    for pattern, relation, reverse in RULES:
        if match := pattern.fullmatch(phrase):
            a, b = map(entity, match.groups())
            if a and b and a != b:
                return (b, relation, a) if reverse else (a, relation, b)
    if match := STATUS.fullmatch(phrase):
        subject = entity(match[1])
        if subject:
            return subject, "unavailable" if match[2].casefold() != "available" else "available", ""
    return None


def sentences(body):
    offset = 0
    for boundary in BREAK.finditer(body):
        yield offset, body[offset:boundary.start()]
        offset = boundary.end()
    yield offset, body[offset:]


def compile_prose(sources):
    records = []
    observed = set()
    namespaces = {}
    recognized = 0
    documents = [source for source in sources if not marked(source)]
    labels = Counter(key(Path(source.path).stem.replace("-", " ").replace("_", " ")) for source in documents)
    for source in sorted(documents, key=lambda source: source.path):
        scope = key(Path(source.path).stem.replace("-", " ").replace("_", " "))
        if (labels[scope] != 1 or not re.fullmatch(ENTITY, scope) or CONTEXT.search(scope)
                or any(marker in source.text for marker in ("```", "~~~", "<!--", "</", "\f"))):
            continue
        namespaces[scope] = "prose-prerequisites/v1:" + source.path
        rows, cautions, previous = defaultdict(list), [], []
        heading_context = {}
        section = 0
        for paragraph in PARAGRAPH.finditer(source.text):
            text = paragraph[0]
            if text.lstrip().startswith(">"):
                if CONTEXT.search(text) or RELATION_HINT.search(text):
                    cautions.append(key(text))
                continue
            lines = text.splitlines(keepends=True)
            body_start = 0
            while lines and re.match(r"[ \t]*#{1,6} ", lines[0]):
                section += 1
                title = lines[0].lstrip()
                level = len(title) - len(title.lstrip("#"))
                heading_context = {n: qualified for n, qualified in heading_context.items() if n < level}
                heading_context[level] = bool(CONTEXT.search(title))
                body_start += len(lines.pop(0))
            body = text[body_start:]
            paragraph_qualified = any(heading_context.values()) or bool(CONTEXT.search(body))
            if paragraph_qualified or STRUCTURE.search(body) or any(c in body for c in ('"', '`', '“', '”', '‘', '’')):
                if CONTEXT.search(body) or RELATION_HINT.search(body):
                    cautions.append(key(body))
                if CONTEXT.search(body) and ANAPHOR.search(body):
                    cautions.extend(previous)
                previous = []
                continue
            previous = []
            for offset, raw in sentences(body):
                literal = raw.strip()
                if not literal:
                    continue
                parsed = fact(literal)
                if parsed is None:
                    if RELATION_HINT.search(literal):
                        cautions.append(key(literal))
                        if ANAPHOR.search(literal):
                            cautions.extend(previous)
                    continue
                begin = paragraph.start() + body_start + offset + len(raw) - len(raw.lstrip())
                end = begin + len(literal)
                excerpt = Excerpt(digest(f"{source.id}:{begin}:{end}"), source.id, begin, end, literal)
                row = Record(scope, *parsed, excerpt)
                recognized += 1
                if recognized > MAX_RECORDS:
                    raise ValueError(f"Prose discovery supports at most {MAX_RECORDS} prerequisite records")
                rows[section].append(row)
                previous.extend(filter(None, (row.subject, row.target)))
        # A nearby unparsed qualification is not silently discarded if it touches a premise.
        groups = [{name for row in group for name in (row.subject, row.target) if name} for group in rows.values()]
        observed.update((scope, name) for name in chain.from_iterable(groups))
        shared = {name for name, count in Counter(chain.from_iterable(groups)).items() if count > 1}
        vetoed = {name for names in groups for name in names
                  if any(contains(caution, name) for caution in cautions)}
        vetoed |= shared
        records.extend(row for row in chain.from_iterable(rows.values()) if row.subject not in vetoed and row.target not in vetoed)
    return Premises(records, observed_entities=observed, namespaces=namespaces)


def quote_source_ids(premises, query):
    if UNSUPPORTED_QUALIFIER.search(key(query)):
        return set()
    scopes = premises.matching_scopes(query)
    if not scopes:
        roots = premises.roots(query)
        if not roots:
            return set()
        scopes = {scope for scope, _ in roots}
    return {row.excerpt.source_id for row in premises.records.values() if row.scope in scopes}
