"""Turn documents into passages that can be found and quoted on their own."""
import hashlib
import re
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Tuple


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    metadata: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    metadata: Dict[str, str] = field(default_factory=dict)

    @property
    def header(self) -> str:
        if not self.section:
            return self.title
        repeated = self.section == self.title or self.section.startswith(f"{self.title} > ")
        return self.section if repeated else f"{self.title} > {self.section}"

    @property
    def index_text(self) -> str:
        """What is searched: the passage plus where it came from, so 'this requirement' is findable."""
        return f"{self.header}\n{self.text}"


_UNDERLINE = re.compile(r"^([=*\-~^\"#+])\1{3,}\s*$")
_MARKDOWN = re.compile(r"^(#{1,6})\s+(.*\S)")


def _sections(text: str) -> Iterator[Tuple[str, str]]:
    """Yield (section path, body). Understands Markdown headings and underlined (RST) headings."""
    path: List[Tuple[int, str]] = []
    levels: List[str] = []  # RST levels are whatever order the underline characters first appear in
    body: List[str] = []
    lines = text.splitlines()
    index = 0
    in_fence = False

    def section() -> str:
        return " > ".join(name for _, name in path)

    while index < len(lines):
        line = lines[index]
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        level, name, used = 0, "", 1
        markdown = None if in_fence else _MARKDOWN.match(line)
        if markdown:
            level, name = len(markdown.group(1)), markdown.group(2)
        elif (not in_fence and line.strip() and not line[0].isspace() and index + 1 < len(lines)
              and (rule := _UNDERLINE.match(lines[index + 1])) and len(lines[index + 1].rstrip()) >= len(line) - 1):
            mark = rule.group(1)
            if mark not in levels:
                levels.append(mark)
            level, name, used = levels.index(mark) + 1, line.strip(), 2
        if level:
            if any(part.strip() for part in body):
                yield section(), "\n".join(body)
            body = []
            path = [(lv, nm) for lv, nm in path if lv < level] + [(level, name)]
        else:
            body.append(line)
        index += used
    if any(part.strip() for part in body):
        yield section(), "\n".join(body)


def _split_long(block: str, limit: int) -> List[str]:
    """Split an oversized block at line ends, or at sentence ends when it is one long line."""
    pieces = block.splitlines(keepends=True) if "\n" in block else re.split(r"(?<=[.!?])(?=\s)", block)
    parts, current = [], ""
    for piece in pieces:
        while len(piece) > limit:
            head, piece = piece[:limit], piece[limit:]
            parts += [p for p in (current, head) if p]
            current = ""
        if current and len(current) + len(piece) > limit:
            parts.append(current)
            current = ""
        current += piece
    return parts + ([current] if current else [])


def _pack(body: str, size: int, overlap: int) -> List[str]:
    """Join whole paragraphs up to `size`. A short last paragraph is repeated in the next passage."""
    blocks = [part for raw in re.split(r"\n\s*\n", body) if raw.strip()
              for part in (_split_long(raw, size) if len(raw) > size else [raw])]
    passages, current = [], []
    for block in blocks:
        if current and sum(map(len, current)) + len(block) > size:
            passages.append("\n\n".join(current))
            current = [current[-1]] if len(current[-1]) <= overlap and len(current[-1]) + len(block) <= size else []
        current.append(block)
    return passages + (["\n\n".join(current)] if current else [])


_ENTRY = re.compile(r"^\S.{0,140}$")


def _entries(body: str) -> List[Tuple[str, str]]:
    """
    Split a reference section into its entries: a line at the margin followed by an indented
    description, like 'str.zfill(width)' or a glossary term. Prose around them keeps an empty name.
    """
    blocks, parts, name = re.split(r"\n\s*\n", body), [], ""
    for position, block in enumerate(blocks):
        first = block.strip("\n").split("\n")
        indented = block.strip("\n")[:1].isspace()
        following = next((b.strip("\n") for b in blocks[position + 1:] if b.strip()), "")
        starts = (not indented and len(first) <= 3 and all(map(_ENTRY.match, first))
                  and following[:1].isspace() and not first[-1].rstrip().endswith((":", ".", ",")))
        if starts:
            name = " ".join(line.strip() for line in first)
        elif not indented:
            name = ""
        if parts and parts[-1][0] == name:
            parts[-1][1].append(block)
        else:
            parts.append((name, [block]))
    return [(name, "\n\n".join(group)) for name, group in parts]


def _make(document: Document, section: str, text: str) -> Chunk:
    digest = hashlib.sha256(f"{document.doc_id}\0{section}\0{text}".encode()).hexdigest()[:12]
    return Chunk(f"{document.doc_id}#{digest}", document.doc_id, document.title, section, text, document.metadata)


def chunk_by_structure(document: Document, size: int = 800, overlap: int = 200, entries: bool = True) -> List[Chunk]:
    chunks = []
    for section, body in _sections(document.text):
        for name, text in (_entries(body) if entries else [("", body)]):
            path = " > ".join(filter(None, (section, name)))
            chunks += [_make(document, path, passage.strip("\n")) for passage in _pack(text, size, overlap)]
    return list({chunk.chunk_id: chunk for chunk in chunks}.values())


def chunk_fixed(document: Document, size: int = 1200, overlap: int = 200) -> List[Chunk]:
    """The usual baseline: cut every `size` characters, ignoring structure."""
    text, step = document.text, size - overlap
    return [_make(document, "", text[start:start + size]) for start in range(0, max(1, len(text) - overlap), step)]
