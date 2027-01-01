import pytest

from create_run_file import write_run_file
from data import clean, load_products
from search import (
    CONFIG,
    build_query,
    find_negated,
    retrieve,
    rm3_terms,
    strictly_decreasing,
)
from validate_run import check_run


@pytest.mark.parametrize(
    "query, expected",
    [
        ("couch pillows not covers", "covers"),
        ("gift card not digital for women", "digital"),
        ("women no show socks", "show socks"),
        ("boots no 7 serum", ""),
        ("how not to diet", ""),
        ("no u card game", ""),
        ("airpod2 wireless", ""),
    ],
)
def test_find_negated(query, expected):
    assert find_negated(query, ["not", "no"]) == expected


def test_negation_becomes_must_not():
    assert "must_not" in build_query("couch pillows not covers", CONFIG)["bool"]
    assert "must_not" not in build_query("couch pillows", CONFIG)["bool"]


def test_clean_removes_noise():
    text = (
        "From the brand Previous page Other Brand Visit the Store "
        "Product Description Soft &amp; warm. Read more "
        "Product Description Soft &amp; warm. "
        "Compare with similar items Other Brand Pillow"
    )
    assert clean(text) == "Soft & warm."


def test_products_without_catalogue():
    products = list(load_products())
    assert len(products) == 4
    assert products[1]["colour"] == "Beige"
    assert products[2]["description"] == ""


def test_rm3_skips_query_terms():
    hits = [{"_score": 2.0, "_source": {"title": "Red shoes for running"}}]
    assert {term for term, _ in rm3_terms("shoes", hits, CONFIG)} == {"red", "running"}
    assert rm3_terms("shoes", [], CONFIG) == []


def test_scores_never_tie():
    scores = [score for _, score in strictly_decreasing([("a", 1), ("b", 1), ("c", 0.99999)])]
    assert scores[0] > scores[1] > scores[2]


def test_validator(tmp_path):
    path = tmp_path / "good.txt"
    write_run_file(path, {"q1": [("a", 1, 2.0), ("b", 2, 1.0)]}, "tag")
    assert check_run(path, {"q1"}, {"a", "b"}) == ([], {"tag"}, [2])
    assert check_run(path, {"q1", "q2"})[0]
    assert check_run(path, {"q1"}, {"a"})[0]
    path.write_text("q1 Q0 a 1 2.0 tag\nq1 Q0 a 2 2.0 other\n\nq1 Q0 c 3 nan tag\n")
    errors = " ".join(check_run(path)[0])
    for problem in ("line 3", "not finite", "duplicate", "tied", "one run tag"):
        assert problem in errors


def test_fuzzy_fallback_only_without_hits():
    class Client:
        def __init__(self, first):
            self.answers = [first, ["fuzzy"]]

        def search(self, **options):
            return {"hits": {"hits": self.answers.pop(0)}}

    assert retrieve(Client([]), "index", "jeapordy") == ["fuzzy"]
    assert retrieve(Client(["exact"]), "index", "jeopardy") == ["exact"]
