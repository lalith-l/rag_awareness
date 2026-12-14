from awareness.chunking import chunk_body, prepare_markdown, token_windows


class WordTokenizer:
    def encode_spans(self, text: str) -> list[tuple[int, int]]:
        import re

        return [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]


def test_front_matter_and_shortcode_are_removed():
    raw = """---
title: "Remote work"
---
See {{< card >}} the [policy](https://example.com/policy).
"""
    title, body = prepare_markdown(raw)
    assert title == "Remote work"
    assert "card" not in body
    assert "policy" in body
    assert "example.com" not in body


def test_windows_overlap_and_drop_tiny_tail():
    ids = list(range(30))
    windows = token_windows(ids, size=10, overlap=2)
    assert windows[0] == list(range(10))
    assert windows[1][0] == 8
    # 30 tokens, step 8. The 6-token tail is dropped, leaving 16..25.
    assert windows[-1] == list(range(16, 26))


def test_chunk_body_does_not_cross_headings():
    body = "## Alpha\n" + " ".join(f"a{i}" for i in range(20)) + "\n## Beta\n" + " ".join(
        f"b{i}" for i in range(20)
    )
    drafts = chunk_body(body, WordTokenizer(), size=12, overlap=2)
    assert drafts
    assert all(draft.heading in {"Alpha", "Beta"} for draft in drafts)
    alpha = " ".join(draft.text for draft in drafts if draft.heading == "Alpha")
    assert "b0" not in alpha
    assert "a0" in alpha


def test_tiny_section_is_kept_when_it_is_the_only_window():
    drafts = chunk_body(
        "## Note\nkeep these eight tokens inside this section now",
        WordTokenizer(),
        size=50,
        overlap=5,
    )
    assert len(drafts) == 1
    assert drafts[0].heading == "Note"
    assert "eight tokens" in drafts[0].text


def test_chunk_text_keeps_original_casing():
    drafts = chunk_body(
        "## Policy\nThe Remote Work Policy Allows a Home Office.",
        WordTokenizer(),
        size=50,
        overlap=5,
    )
    assert drafts[0].text.startswith("The Remote Work Policy")
