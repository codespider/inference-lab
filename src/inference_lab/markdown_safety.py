"""Keep rendered Markdown from making the browser fetch external resources.

The guarantee does not depend on agreeing with the browser's Markdown parser:

* Top-level fenced and indented code blocks are split out and rendered as
  code (``st.code``), so they never pass through a Markdown renderer.
* In everything else, every remaining ``![`` is broken with an invisible
  word joiner. A Markdown image needs ``!`` immediately followed by ``[``,
  so no image can survive, whatever parser renders the text. Raw HTML such as
  ``<img>`` is escaped by Streamlit.

Placeholders that show an image's alt text and address are a presentation
nicety layered on top, resolved with a CommonMark parser so reference-style
images show their real address.
"""

import bisect
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

from markdown_it import MarkdownIt
from markdown_it.common.utils import normalizeReference

WORD_JOINER = "\u2060"

# Every pattern here is linear: alternatives start with distinct characters
# and nesting is bounded (two levels), with the innermost level unable to
# contain its own opening delimiter, so a failed attempt never rescans text
# beyond the next few brackets or parentheses.
_TICKS = re.compile(r"`+")
_BLANK_LINE = re.compile(r"(?=\n[ \t]*\n)")
_BRACKETS = r"\[(?:[^\[\]\\]|\\.|\[(?:[^\[\]\\]|\\.)*\])*\]"
_ALT = r"(?:[^\[\]\\]|\\.|" + _BRACKETS + r")*"
_PARENS = r"\((?:[^()\\]|\\.|\((?:[^()\\]|\\.)*\))*\)"
# ``<...>`` destinations may hold unbalanced parentheses; ``<`` is excluded
# from the plain alternative so the two cannot match the same text.
_DESTINATION = r"(?:<[^<>\n]*>)?(?:[^()<\\]|\\.|" + _PARENS + r")*"
_INLINE_IMAGE = re.compile(
    r"!\[(" + _ALT + r")\]\((" + _DESTINATION + r")\)", re.DOTALL
)
# Full ``![alt][label]``, collapsed ``![alt][]`` and shortcut ``![alt]``.
_REFERENCE_IMAGE = re.compile(r"!\[(" + _ALT + r")\](?:\[([^\[\]]*)\])?(?![(\[:])")


@dataclass(frozen=True)
class Part:
    """A piece of a message: Markdown prose or a code block."""

    kind: Literal["markdown", "code"]
    text: str
    language: str = ""


@lru_cache(maxsize=1)
def _parser() -> MarkdownIt:
    return MarkdownIt("commonmark").enable(["table", "strikethrough"])


def _plain(text: str) -> str:
    return " ".join(text.replace("`", "'").split())


def _placeholder(alt: str, url: str) -> str:
    parts = [f"`{p}`" for p in (_plain(alt), _plain(url)) if p]
    return "Image not loaded: " + " ".join(parts) if parts else "Image not loaded"


def _code_spans(text: str) -> list[tuple[int, int]]:
    """Inline code spans as ``(start, end)``, in O(n log n).

    A span opens at a backtick run not preceded by a backslash and closes at
    the next run of the same length, unless a blank line comes first. An
    unmatched run is literal text, and scanning resumes after it.
    """
    runs = [(m.start(), m.end()) for m in _TICKS.finditer(text)]
    blanks = [m.start() for m in _BLANK_LINE.finditer(text)]
    following: list[int | None] = [None] * len(runs)
    latest: dict[int, int] = {}
    for i in range(len(runs) - 1, -1, -1):
        length = runs[i][1] - runs[i][0]
        following[i] = latest.get(length)
        latest[length] = i
    spans = []
    i = 0
    while i < len(runs):
        start, end = runs[i]
        j = following[i]
        if j is not None and (start == 0 or text[start - 1] != "\\"):
            close_start, close_end = runs[j]
            k = bisect.bisect_left(blanks, end)
            if k == len(blanks) or blanks[k] >= close_start:
                spans.append((start, close_end))
                i = j + 1
                continue
        i += 1
    return spans


def _with_placeholders(text: str, references: dict[str, Any]) -> str:
    md = _parser()

    def inline(match: re.Match[str]) -> str:
        # Let the parser read the destination: angle brackets, spaces,
        # escapes and titles are then handled exactly as Markdown does.
        for token in md.parseInline(match.group(0), {"references": references}):
            for child in token.children or []:
                if child.type == "image":
                    alt = "".join(c.content for c in child.children or [])
                    src = str(child.attrGet("src") or "")
                    return _placeholder(alt, md.normalizeLinkText(src))
        return _placeholder(match.group(1), match.group(2))

    def reference(match: re.Match[str]) -> str:
        label = match.group(2) or match.group(1)
        found = references.get(normalizeReference(label))
        if not found:
            return match.group(0)  # not an image; the safety net still applies
        return _placeholder(match.group(1), md.normalizeLinkText(found["href"]))

    def outside_code(chunk: str) -> str:
        chunk = _INLINE_IMAGE.sub(inline, chunk)
        return _REFERENCE_IMAGE.sub(reference, chunk)

    out: list[str] = []
    last = 0
    for start, end in _code_spans(text):
        out.append(outside_code(text[last:start]))
        out.append(text[start:end])
        last = end
    out.append(outside_code(text[last:]))
    return "".join(out)


def _escape_label(label: str) -> str:
    return re.sub(r"([\\\[\]])", r"\\\1", label)


def _definitions(references: dict[str, Any]) -> str:
    """Link definitions as Markdown, so links resolve in every part.

    Splitting out code blocks puts text into separate Markdown elements; a
    definition in one element would not otherwise reach links in another.
    """
    lines = []
    for label, ref in references.items():
        href = str(ref.get("href", "")).replace("<", "%3C").replace(">", "%3E")
        line = f"[{_escape_label(label)}]: <{href}>"
        title = str(ref.get("title") or "")
        if title:
            escaped = title.replace("\\", "\\\\").replace('"', '\\"')
            line += f' "{escaped}"'
        lines.append(line)
    return "\n".join(lines)


def _safe_markdown(text: str, references: dict[str, Any]) -> str:
    text = _with_placeholders(text, references)
    if references and "[" in text:
        text = f"{text}\n\n{_definitions(references)}"
    # Safety net, independent of any parser: no "![" may reach the renderer.
    return text.replace("![", "!" + WORD_JOINER + "[")


def safe_parts(text: str) -> tuple[Part, ...]:
    """Split a message into Markdown and code parts that cannot load images.

    Deliberately not cached here: a process-wide cache would keep private
    conversation text alive after its session ends. Callers cache per session.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    env: dict[str, Any] = {}
    tokens = _parser().parse(text, env)
    references = env.get("references", {})
    lines = text.split("\n")
    parts: list[Part] = []
    cursor = 0

    def prose(start: int, end: int) -> None:
        chunk = "\n".join(lines[start:end]).strip("\n")
        if chunk.strip():
            parts.append(Part("markdown", _safe_markdown(chunk, references)))

    for token in tokens:
        if token.type not in ("fence", "code_block") or token.level != 0:
            continue
        if token.map is None:
            continue
        start, end = token.map
        prose(cursor, start)
        language = token.info.strip().split(" ")[0] if token.type == "fence" else ""
        parts.append(Part("code", token.content.rstrip("\n"), language))
        cursor = end
    prose(cursor, len(lines))
    return tuple(parts)
