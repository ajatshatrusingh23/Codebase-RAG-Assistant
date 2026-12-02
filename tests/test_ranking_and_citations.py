import pytest

from codebase_rag.citations import check_citations, merge_ranges
from codebase_rag.evals import (
    DatasetError,
    Target,
    first_relevant_rank,
    paired_bootstrap,
    resolve_symbol,
)
from codebase_rag.search import SearchHit, bm25_idf, rrf_fuse

from .conftest import MODELS_PY


def test_rrf_rewards_agreement_between_retrievers():
    fused = rrf_fuse({"vector": [1, 2, 3], "keyword": [3, 4, 1]}, k=60)
    order = [item for item, _, _ in fused]
    assert order[:2] == [1, 3]  # found by both lists
    assert dict((item, ranks) for item, _, ranks in fused)[1] == {"vector": 1, "keyword": 3}
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 63)


def test_bm25_idf_prefers_rare_terms():
    assert bm25_idf(1000, 2) > bm25_idf(1000, 200) > bm25_idf(1000, 999) > 0


LINES = {"src/app/main.py": 120, "src/app/util.py": 40, "README.md": 10}


def test_citations_are_extracted_in_common_formats():
    answer = (
        "See `src/app/main.py:12-30` and src/app/util.py:7, also README.md:2–4. "
        "A URL https://example.com:443/x is not a citation."
    )
    cited = [(c.path, c.start_line, c.end_line) for c in check_citations(answer, LINES, {})]
    assert cited == [("src/app/main.py", 12, 30), ("src/app/util.py", 7, 7), ("README.md", 2, 4)]


def test_citations_are_verified_only_when_the_model_saw_the_lines():
    seen = {"src/app/main.py": [(10, 20), (21, 40)]}
    answer = "main.py:12-30 is fine; src/app/main.py:35-50 was not fully shown."
    first, second = check_citations(answer, LINES, seen)
    assert first.path == "src/app/main.py" and first.verified  # suffix resolved, ranges merged
    assert second.exists and not second.grounded and not second.verified


def test_citations_to_missing_files_or_lines_do_not_exist():
    answer = "src/app/gone.py:1-3 and src/app/util.py:39-80"
    missing, too_long = check_citations(answer, LINES, {"src/app/util.py": [(1, 40)]})
    assert not missing.exists and not too_long.exists


def test_merge_ranges_joins_adjacent_spans():
    assert merge_ranges([(5, 9), (1, 3), (4, 4), (12, 15)]) == [(1, 9), (12, 15)]


def test_resolve_symbol_includes_decorators():
    assert resolve_symbol(MODELS_PY, "apply_discount") == (26, 29)
    start, end = resolve_symbol(MODELS_PY, "Order.as_json")
    assert MODELS_PY.splitlines()[start - 1].strip() == "@property"
    with pytest.raises(DatasetError):
        resolve_symbol(MODELS_PY, "Order.missing")


def _hit(path: str, start: int, end: int) -> SearchHit:
    return SearchHit(0, path, None, "block", start, end, "", 0.0)


def test_first_relevant_rank_needs_same_file_and_overlap():
    targets = [Target("a.py", 10, 20)]
    hits = [_hit("b.py", 10, 20), _hit("a.py", 1, 9), _hit("a.py", 18, 40)]
    assert first_relevant_rank(hits, targets) == 3
    assert first_relevant_rank(hits[:2], targets) is None


def test_paired_bootstrap_interval_contains_the_observed_difference():
    a = [True] * 9 + [False]
    b = [True] * 7 + [False] * 3
    diff, low, high = paired_bootstrap(a, b, samples=2000)
    assert diff == pytest.approx(0.2)
    assert low <= diff <= high
