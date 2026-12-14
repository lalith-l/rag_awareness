"""Turn handbook markdown into token windows that fit the embedding model.

Chunking is heading-aware so a window does not start in one section and end in the next.
Windows use the embedder's tokenizer so a chunk is not truncated later.
The stored text is a slice of the original markdown, not decoded token ids.
bge-small's tokenizer is uncased and would otherwise lowercase the handbook.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, TypeVar

_FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
_SHORTCODE = re.compile(r"\{\{[<\%].*?[>\%]\}\}", re.DOTALL)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HEADING = re.compile(r"^(#{2,3})\s+(.+?)\s*$", re.MULTILINE)
_H1 = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


class Tokenizer(Protocol):
    def encode_spans(self, text: str) -> list[tuple[int, int]]: ...


@dataclass(frozen=True)
class ChunkDraft:
    heading: str
    text: str
    token_count: int


def prepare_markdown(raw: str) -> tuple[str, str]:
    """Return (title, body). Front matter, shortcodes, and images are removed from the body."""
    title = ""
    body = raw
    match = _FRONT_MATTER.match(raw)
    if match:
        for line in match.group(1).splitlines():
            if line.startswith("title:"):
                title = line.split(":", 1)[1].strip().strip('"').strip("'")
                break
        body = raw[match.end() :]
    body = _HTML_COMMENT.sub(" ", body)
    body = _SHORTCODE.sub(" ", body)
    body = _IMAGE.sub(" ", body)
    body = _LINK.sub(r"\1", body)
    if not title:
        h1 = _H1.search(body)
        title = h1.group(1).strip() if h1 else ""
    return title, body.strip()


def split_sections(body: str) -> list[tuple[str, str]]:
    """Split on h2/h3. Text before the first heading has an empty heading."""
    matches = list(_HEADING.finditer(body))
    if not matches:
        return [("", body.strip())] if body.strip() else []
    sections: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        lead = body[: matches[0].start()].strip()
        if lead:
            sections.append(("", lead))
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        text = body[start:end].strip()
        if text:
            sections.append((match.group(2).strip(), text))
    return sections


_T = TypeVar("_T")


def token_windows(ids: list[_T], size: int, overlap: int) -> list[list[_T]]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError(f"bad window size={size} overlap={overlap}")
    if not ids:
        return []
    step = size - overlap
    windows: list[list[int]] = []
    start = 0
    while start < len(ids):
        piece = ids[start : start + size]
        windows.append(piece)
        if start + size >= len(ids):
            break
        start += step
    if len(windows) >= 2 and len(windows[-1]) < 32:
        windows.pop()
    if len(windows) == 1 and len(windows[0]) < 8:
        return []
    return windows


def chunk_body(
    body: str,
    tokenizer: Tokenizer,
    *,
    size: int,
    overlap: int,
) -> list[ChunkDraft]:
    drafts: list[ChunkDraft] = []
    for heading, section in split_sections(body):
        spans = tokenizer.encode_spans(section)
        for window in token_windows(spans, size, overlap):
            start, end = window[0][0], window[-1][1]
            if end <= start:
                continue
            text = section[start:end].strip()
            if not text:
                continue
            drafts.append(ChunkDraft(heading=heading, text=text, token_count=len(window)))
    return drafts
