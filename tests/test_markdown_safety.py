"""Markdown safety; needs the optional ``ui`` extra (markdown-it-py)."""

import os
import random
import re
import time
from typing import Any

import pytest

if os.environ.get("INFERENCE_LAB_REQUIRE_UI") != "1":
    pytest.importorskip("markdown_it")

from markdown_it import MarkdownIt

from inference_lab import markdown_safety
from inference_lab.markdown_safety import WORD_JOINER, Part, safe_parts

pytestmark = pytest.mark.ui

# Check parser: CommonMark plus GFM tables/strikethrough. This is the same
# library as production, so it is not independent of it; the parser-free
# "no ![" assertion is the real invariant, and the manual browser canary
# check (docs/mlx.md) covers Streamlit's actual renderer.
_CHECK = MarkdownIt("commonmark").enable(["table", "strikethrough"])


def images(markdown: str) -> list[str]:
    found: list[str] = []

    def walk(tokens: Any) -> None:
        for token in tokens or []:
            if token.type == "image":
                found.append(token.attrGet("src"))
            walk(token.children)

    walk(_CHECK.parse(markdown))
    return found


def markdown_of(text: str) -> list[str]:
    return [p.text for p in safe_parts(text) if p.kind == "markdown"]


HOSTILE = [
    "see ![a cat](http://evil.test/c.png) now",
    # Review repro 1: a "code span" that the block parser splits apart.
    "`a\n# ![x](https://example.invalid/x) `",
    # Review repro 2: tilde fence with CRLF line endings.
    "~~~\r\ncode\r\n~~~\r\n![x](https://example.invalid/x)\r\n",
    "a\r![x](https://example.invalid/cr)",
    "![alt][ref]\n\n[ref]: http://evil.test/x.png",
    "![alt][]\n\n[alt]: http://evil.test/x.png",
    "![alt]\n\n[alt]: http://evil.test/x.png",
    "![a [b]](http://evil.test/(x))",
    "[![a](http://evil.test/i.png)](http://link.test)",
    "  ```\n![a](http://evil.test/x)\n```",
    "\\`![a](http://evil.test/x)\\`",
    "- item\n  ```\n  code\n  ```\n- ![a](http://evil.test/x)",
    "- item\n  ```\ncode\n![a](http://evil.test/x)",
    "> quote ![a](http://evil.test/q)\n> > nested ![b](http://evil.test/n)",
    "| h |\n|---|\n| ![a](http://evil.test/t) |",
    "## heading ![a](http://evil.test/h)",
    "``` x`y\n![a](http://evil.test/x)",
    "`a\n\n![a](http://evil.test/x) `",
    "``![a](http://evil.test/x)` ![b](http://evil.test/y)",
    "[^1]: ![a](http://evil.test/footnote)\n\nText[^1]",
    "*![a](http://evil.test/em)*  ~~![b](http://evil.test/s)~~",
    '![a](<http://evil.test/x y.png> "title")',
]


@pytest.mark.parametrize("text", HOSTILE)
def test_no_image_survives_any_markdown_part(text: str) -> None:
    for chunk in markdown_of(text):
        assert images(chunk) == []
        assert "![" not in chunk  # the parser-independent invariant


@pytest.mark.parametrize("text", HOSTILE)
def test_no_image_survives_any_streamed_prefix(text: str) -> None:
    for i in range(len(text) + 1):
        for chunk in markdown_of(text[:i]):
            assert images(chunk) == [] and "![" not in chunk


def test_inline_image_placeholder_shows_alt_and_address() -> None:
    [chunk] = markdown_of("see ![a cat](http://evil.test/c.png) now")
    assert chunk == "see Image not loaded: `a cat` `http://evil.test/c.png` now"


@pytest.mark.parametrize(
    "text",
    [
        "![abc][a]\n\n[a]: https://example.invalid/x",  # full
        "![abc][]\n\n[abc]: https://example.invalid/x",  # collapsed
        "![abc]\n\n[abc]: https://example.invalid/x",  # shortcut
        "![abc][A]\n\n[a]: https://example.invalid/x",  # labels are case-insensitive
    ],
)
def test_reference_images_get_real_placeholders(text: str) -> None:
    [chunk] = markdown_of(text)
    assert "Image not loaded: `abc` `https://example.invalid/x`" in chunk
    assert images(chunk) == []


def test_links_sharing_a_definition_still_work() -> None:
    text = "![pic][d] and [link][d]\n\n[d]: https://example.test/page"
    [chunk] = markdown_of(text)
    html = _CHECK.render(chunk)
    assert '<a href="https://example.test/page">link</a>' in html
    assert "<img" not in html


def test_unknown_reference_is_not_an_image_and_is_broken() -> None:
    [chunk] = markdown_of("![nothing here]")
    assert chunk == "!" + WORD_JOINER + "[nothing here]"


def test_top_level_code_blocks_become_code_parts_unchanged() -> None:
    text = (
        "intro\n\n```py\nx = '![a](http://x/y)'\n```\n\n~~~\n![b](u)\n~~~\n\n"
        "    indented ![c](u)\n\nafter ![d](http://x/d)"
    )
    parts = safe_parts(text)
    assert [p.kind for p in parts] == ["markdown", "code", "code", "code", "markdown"]
    assert parts[1] == Part("code", "x = '![a](http://x/y)'", "py")
    assert parts[2] == Part("code", "![b](u)", "")
    assert parts[3].text == "indented ![c](u)"
    assert parts[4].text.startswith("after Image not loaded")


def test_unclosed_fence_is_code_to_the_end() -> None:
    parts = safe_parts("text\n```\n![a](http://x/y)")
    assert parts[-1] == Part("code", "![a](http://x/y)", "")


def test_inline_code_looks_unchanged() -> None:
    [chunk] = markdown_of("use `![a](http://x/y)` in docs")
    # Visually identical; the invisible joiner stops it being an image.
    assert chunk.replace(WORD_JOINER, "") == "use `![a](http://x/y)` in docs"
    assert images(chunk) == []


def test_ordinary_markdown_is_unchanged() -> None:
    text = "# Title\n\n- a [link](http://l.test)\n- **b** and `code`\n\n> quote"
    assert markdown_of(text) == [text]


def test_crlf_is_normalized() -> None:
    assert markdown_of("a\r\nb") == ["a\nb"]


def rendered_links(text: str) -> list[str]:
    hrefs: list[str] = []

    def walk(tokens: Any) -> None:
        for token in tokens or []:
            if token.type == "link_open":
                hrefs.append(str(token.attrGet("href")))
            walk(token.children)

    for chunk in markdown_of(text):
        walk(_CHECK.parse(chunk))
    return hrefs


def test_reference_links_resolve_across_extracted_code_blocks() -> None:
    """RE-005: definitions must reach links in other Markdown parts."""
    text = "![alt][d] [docs][d]\n\n~~~\ncode\n~~~\n\n[d]: https://example.invalid"
    parts = safe_parts(text)
    assert [p.kind for p in parts] == ["markdown", "code", "markdown"]
    first = parts[0].text
    assert "Image not loaded: `alt` `https://example.invalid`" in first
    assert rendered_links(text) == ["https://example.invalid"]
    assert all(images(chunk) == [] for chunk in markdown_of(text))


def test_definition_before_code_reaches_link_after_it() -> None:
    text = '[d]: https://example.invalid/x "Title"\n\n```\nc\n```\n\nsee [docs][d]'
    assert rendered_links(text) == ["https://example.invalid/x"]
    html = _CHECK.render(markdown_of(text)[-1])
    assert 'title="Title"' in html


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("![cat](<https://example.invalid/a b>)", "https://example.invalid/a b"),
        ('![cat](https://example.invalid/a "A title")', "https://example.invalid/a"),
        ("![cat](https://example.invalid/a\\_b)", "https://example.invalid/a_b"),
        ("![cat](https://example.invalid/(x))", "https://example.invalid/(x)"),
    ],
)
def test_placeholder_shows_the_full_destination(text: str, shown: str) -> None:
    [chunk] = markdown_of(text)
    assert chunk == f"Image not loaded: `cat` `{shown}`"


def test_safe_parts_keeps_no_process_wide_cache() -> None:
    """RE-002: message text must not outlive its session in a shared cache."""
    assert not hasattr(safe_parts, "cache_info")


# The previous code-span regex, kept only as an oracle on short inputs: it
# needs polynomial time on long backtick-heavy text (CodeQL py/polynomial-redos).
_OLD_CODE_SPAN = re.compile(
    r"(?<![\\`])(`+)(?!`)((?:(?!\n[ \t]*\n).)+?)(?<!`)\1(?!`)", re.DOTALL
)


def test_code_spans_match_the_previous_definition() -> None:
    rng = random.Random(1)
    for _ in range(20000):
        text = "".join(
            rng.choice("``` a\\\n\t![]()") for _ in range(rng.randint(0, 30))
        )
        expected = [(m.start(), m.end()) for m in _OLD_CODE_SPAN.finditer(text)]
        assert markdown_safety._code_spans(text) == expected, repr(text)


@pytest.mark.parametrize(
    "unit",
    [
        "`",
        "`x",
        "`" + "``",
        "` \n",
        "![",
        "![a](",
        "![[",
        "![a][",
        "![[[",
        "![a](((",
        "![a](<",
        "![a](<(",
        "![a](\\(",
    ],
)
def test_hostile_input_takes_linear_time(unit: str) -> None:
    def cost(n: int) -> float:
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            markdown_safety._with_placeholders(unit * n, {})
            best = min(best, time.perf_counter() - start)
        return best

    small, large = cost(5000), cost(20000)
    # 4x the input: linear is about 4x, the old quadratic patterns were 16x.
    assert large < max(10 * small, 0.05)


@pytest.mark.parametrize(
    ("text", "url"),
    [
        ("![a [b [c]]](x)", "x"),
        ("![a](<https://example.invalid/a((b))>)", "https://example.invalid/a((b))"),
        ("![a](<https://example.invalid/a(b>)", "https://example.invalid/a(b"),
        ("![a](https://example.invalid/a((b)))", "https://example.invalid/a((b))"),
    ],
)
def test_nested_brackets_and_parentheses_get_a_placeholder(text: str, url: str) -> None:
    (part,) = safe_parts(text)
    assert part.text.startswith("Image not loaded:"), part.text
    assert url in part.text
