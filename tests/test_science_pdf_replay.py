from collections import Counter

from research.science_pdf_replay import load_questions, prepare_pages, shortlist


def test_preserves_pdf_page_boundaries_and_removes_only_footer():
    text = ("A heading\n\n  This is the first\n  paragraph.\n\n"
            "AI for Scientific Discovery: How Researchers Use Claude    1\f"
            "Another page\n  and its text.\f")
    assert prepare_pages(text) == ["A heading\n\nThis is the first paragraph.", "Another page and its text."]


def test_question_manifest_has_exactly_one_hundred_distinct_cases():
    rows = load_questions()
    assert [row["number"] for row in rows] == list(range(1, 101))
    assert len({row["query"] for row in rows}) == 100
    assert all(1 <= n <= 35 for row in rows for n in row["reference_pages"])


def test_retrieval_uses_question_not_reference_pages():
    index = [Counter({"session": 1}), Counter({"calibration": 2}), Counter({"score": 1})]
    weights = {"session": 1, "calibration": 1, "score": 1}
    assert shortlist("What calibration procedure was used?", index, weights, limit=1) == [1]
