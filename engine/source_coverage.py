"""Bounded, exact-quote coverage for compound questions and record limits."""

import re

from engine.admission import Excerpt, digest, terms


OCCURRENCE = re.compile(r"^(did|has|have|had|was|were)\b", re.I)
PLAN_ONLY = re.compile(r"\b(schedule[ds]?|plan(?:ned|s)?|expected|forecast)\b", re.I)
RECORD_GAP = re.compile(r"\b(?:no (?:\w+[ -]){0,3}(?:records?|logs?)\b|(?:records?|logs?) (?:are|were) (?:unavailable|missing)\b|"
                        r"(?:does|do|did) not (?:establish|record) (?:if|whether|that)\b)", re.I)
OLD_SCOPE = re.compile(r"\b(?:under|before) the (?:prior|old|previous)\b", re.I)
CURRENT = re.compile(r"\b(?:under the current|since|after the (?:new|current))\b", re.I)
PARALLEL = re.compile(r"^(what (?:were|are|is) the (?:roles?|functions?|definitions?|purposes?) of) (.+?) and (.+)\?$", re.I)
SPLIT = re.compile(r"\s*(?:;|,\s+and|\band)\s+(?=(?:what|when|where|why|how|which|who|did|does|do|can|is|are)\b)", re.I)
NON_ANCHORS = set("current prior old new policy schedule scheduled record records logs log run ran job after before since "
                  "occur happened happen sunday monday tuesday wednesday thursday friday saturday today yesterday last next "
                  "has have had was were did does do been being under this that officially actually successfully".split())


def question_parts(query):
    parts = SPLIT.split(query)
    if len(parts) == 1 and (match := PARALLEL.fullmatch(query)):
        parts = [f"{match[1]} {part}?" for part in match.group(2, 3)]
    if 1 < len(parts) <= 3 and all(3 <= len(part.split()) <= 48 for part in parts):
        return [part.rstrip("?. ") + "?" for part in parts]
    return []


def focus_terms(query):
    return terms(query) - NON_ANCHORS


def occurrence_evidence(query, sources, hits):
    """Find an explicit record limit only when adjacent text anchors it to this event."""
    if not OCCURRENCE.search(query) or PLAN_ONLY.search(query):
        return hits, None
    current = CURRENT.search(query)
    # A passage can mention a plan and also report an actual outcome. Keep it for review.
    def plan_only(hit):
        return PLAN_ONLY.search(hit.text) and not re.search(r"\b(?:actually|completed|did run|took place|was performed)\b", hit.text, re.I)

    direct = [hit for hit in hits if not plan_only(hit) and not RECORD_GAP.search(hit.text)
              and not (current and OLD_SCOPE.search(hit.text))]
    anchors = focus_terms(query)
    if not anchors:
        return direct, None
    best = None
    rank = 0
    for source in sources:
        for paragraph in re.finditer(r"[^\r\n][\s\S]*?(?=\r?\n[ \t]*\r?\n|\Z)", source.text):
            if len(paragraph[0]) > 700 or not (gap := RECORD_GAP.search(paragraph[0])):
                continue
            ends = [0, *(m.end() for m in re.finditer(r"[.!?]\s+(?=[A-Z])", paragraph[0])), len(paragraph[0])]
            i = next(i for i, (a, b) in enumerate(zip(ends, ends[1:])) if a <= gap.start() < b)
            # Require event terms in the limitation or an immediately neighboring sentence.
            nearby = paragraph[0][ends[max(0, i - 1)]:ends[min(i + 2, len(ends) - 1)]]
            if not (anchors & terms(nearby)):
                continue
            raw = paragraph[0][ends[i]:ends[i + 1]]
            text = raw.strip()
            score = 2 * len(anchors & terms(text)) + len(anchors & terms(nearby))
            if not text or len(text) > 400 or score <= rank:
                continue
            start = paragraph.start() + ends[i] + len(raw) - len(raw.lstrip())
            end = start + len(text)
            rank, best = score, Excerpt(digest(f"{source.id}:{start}:{end}"), source.id, start, end, text)
    return direct, best
