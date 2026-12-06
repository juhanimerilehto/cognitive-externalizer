"""Strict model proposals with independently checked source references."""

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


MAX_SOURCES = 4
MAX_SOURCE_BYTES = 64 * 1024
MAX_EXCERPT = 700
MAX_LIBRARY_FILES = 32
CORE_TERMS = re.compile(r"[^\W_]+", re.UNICODE)
STOP = set("a an and are as at be by can do does for from how i in is it of on or that the to what when which who why with".split())


def terms(text):
    return set(CORE_TERMS.findall(text.casefold())) - STOP


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Source:
    id: str
    path: str
    text: str


@dataclass(frozen=True)
class Excerpt:
    id: str
    source_id: str
    start: int
    end: int
    text: str


def local_path(path):
    path = Path(path)
    if str(path).startswith(("\\\\", "//")):
        raise ValueError("Network paths are not permitted for offline operation")
    if os.name == "nt":
        from ctypes import windll

        if windll.kernel32.GetDriveTypeW(str(path.absolute().anchor)) == 4:
            raise ValueError("Mapped network drives are not permitted for offline operation")
    return path


def read_sources(paths):
    if len(paths) > MAX_SOURCES:
        raise ValueError(f"At most {MAX_SOURCES} source files per session")
    sources = {}
    for path in paths:
        path = local_path(local_path(path).resolve())
        if not path.is_file():
            raise ValueError(f"Source is not a regular file: {path}")
        with path.open("rb") as file:
            data = file.read(MAX_SOURCE_BYTES + 1)
        if len(data) > MAX_SOURCE_BYTES:
            raise ValueError(f"Source exceeds {MAX_SOURCE_BYTES} bytes: {path}")
        content = data.decode("utf-8-sig")
        if not content.strip() or "\x00" in content:
            raise ValueError(f"Source must be nonempty UTF-8 text: {path}")
        location = str(path)
        source_id = digest(location + "\0" + content)
        sources[source_id] = Source(source_id, location, content)
    return list(sources.values())


def read_library(root):
    root = local_path(local_path(root).resolve())
    if not root.exists():
        return []
    if not root.is_dir():
        raise ValueError(f"Local library is not a directory: {root}")
    paths = sorted(path for path in root.iterdir()
                   if path.suffix.casefold() in (".txt", ".md") and not path.is_symlink()
                   and path.resolve().parent == root and path.is_file())
    if len(paths) > MAX_LIBRARY_FILES:
        raise ValueError(f"Local library supports at most {MAX_LIBRARY_FILES} direct .txt or .md files")
    return [source for path in paths for source in read_sources([path])]


def retrieve(question, sources, limit=6, *, context=False):
    query = terms(question)
    ranked = []
    for source in sources:
        for paragraph in re.finditer(r"[^\r\n][\s\S]*?(?=\r?\n[ \t]*\r?\n|\Z)", source.text):
            start = paragraph.start()
            ends = [paragraph.start() + m.end() for m in re.finditer(r"[.!?](?=\s+[^\W\d_])", paragraph[0])]
            previous = None
            for end in (*ends, paragraph.end()):
                raw = source.text[start:end]
                content = raw.strip()
                overlap = query & terms(content)
                if overlap and len(content) <= MAX_EXCERPT:
                    offset = start + len(raw) - len(raw.lstrip())
                    excerpt = Excerpt(
                        digest(f"{source.id}:{offset}:{offset + len(content)}"),
                        source.id, offset, offset + len(content), content,
                    )
                    ranked.append((len(overlap), excerpt))
                if context and previous is not None:
                    window_raw = source.text[previous:end]
                    window = window_raw.strip()
                    if len(window) <= MAX_EXCERPT and (shared := query & terms(window)):
                        offset = previous + len(window_raw) - len(window_raw.lstrip())
                        ranked.append((len(shared) - 0.6, Excerpt(
                            digest(f"{source.id}:{offset}:{offset + len(window)}"), source.id,
                            offset, offset + len(window), window,
                        )))
                previous = start
                start = end
    ranked.sort(key=lambda item: -item[0])
    return [excerpt for _, excerpt in ranked[:limit]]


def neighborhood(source, start, end):
    """Return the containing paragraph as an exact excerpt, if it fits the budget."""
    for match in re.finditer(r"[^\r\n][\s\S]*?(?=\r?\n[ \t]*\r?\n|\Z)", source.text):
        if match.start() <= start < end <= match.end() and len(match[0].strip()) <= MAX_EXCERPT:
            text = match[0].strip()
            left = match.start() + len(match[0]) - len(match[0].lstrip())
            right = left + len(text)
            return Excerpt(digest(f"{source.id}:{left}:{right}"), source.id, left, right, text)
    return None


class ClosedModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Proposal(ClosedModel):
    text: Annotated[str, Field(min_length=1, max_length=400)]
    kind: Literal["claim", "concept"]


class Relation(ClosedModel):
    source: Annotated[int, Field(ge=1, le=6)]
    target: Annotated[int, Field(ge=1, le=6)]
    relation: Literal["depends_on", "supports", "contradicts", "refines", "is_a", "related_to"]


class Draft(ClosedModel):
    proposals: Annotated[list[Proposal], Field(max_length=6)]
    relations: Annotated[list[Relation], Field(max_length=6)]


class SourceSelection(ClosedModel):
    ids: Annotated[list[Literal["E1", "E2", "E3", "E4"]], Field(max_length=4)]


def select_sources(raw, excerpts):
    selection = SourceSelection.model_validate(strict_json(raw))
    if len(set(selection.ids)) != len(selection.ids) or any(key not in excerpts for key in selection.ids):
        raise ValueError("Selected IDs must be distinct and present in the supplied excerpts")
    return [
        ("claim", excerpts[key].text, (excerpts[key].id, excerpts[key].start, excerpts[key].end))
        for key in selection.ids
    ], []


def strict_json(raw):
    def unique(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return fields

    return json.loads(raw, object_pairs_hook=unique)


def validate(raw):
    draft = Draft.model_validate(strict_json(raw))
    statements = []
    seen = set()
    for item in draft.proposals:
        text = item.text.strip()
        if not text or any(ord(char) < 32 or ord(char) == 127 for char in text):
            raise ValueError("Proposal text must be a nonempty single line")
        key = (item.kind, text)
        if key in seen:
            raise ValueError("Duplicate proposal")
        seen.add(key)
        statements.append((item.kind, text, None))
    edges = set()
    for item in draft.relations:
        a, b = item.source - 1, item.target - 1
        if a == b or a >= len(statements) or b >= len(statements):
            raise ValueError("Relation endpoints must be distinct proposals in this response")
        if item.relation in ("contradicts", "related_to"):
            a, b = sorted((a, b))
        edge = (a, b, item.relation)
        if edge in edges:
            raise ValueError("Duplicate relation")
        edges.add(edge)
    return statements, sorted(edges)
