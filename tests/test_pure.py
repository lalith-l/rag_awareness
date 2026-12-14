import numpy as np

from awareness.generate import extractive_answer
from awareness.ranking import set_recall, top_k_ids
from awareness.retrieve import Hit
from awareness.unsafe import cache_key


def test_top_k_breaks_ties_by_smaller_id():
    vectors = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    ids = np.array([30, 10, 20], dtype=np.int64)
    query = np.array([1.0, 0.0], dtype=np.float32)
    assert top_k_ids(vectors, ids, query, 2) == [10, 30]


def test_set_recall_is_overlap_over_reference_size():
    assert set_recall([1, 2, 3], [2, 3, 4]) == 2 / 3


def test_extractive_answer_picks_the_overlapping_sentence():
    hits = [
        Hit(1, "Payroll is closed on Friday. Snacks are in the kitchen.", "", "a.md", "A", 0.1),
        Hit(2, "The remote work policy allows working from home four days a week.", "", "b.md", "B", 0.2),
    ]
    text, citations = extractive_answer("remote work policy from home", hits)
    assert "remote work policy" in text
    assert citations == ["a.md", "b.md"]


def test_cache_key_ignores_the_user():
    # Phase 6 has to change this. The shared key is the leak.
    assert cache_key("Remote   Work", "alice") == cache_key("remote work", "bob")
    assert cache_key("remote work", "alice") != cache_key("other query", "alice")
