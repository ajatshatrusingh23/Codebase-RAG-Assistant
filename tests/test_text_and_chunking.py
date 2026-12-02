from codebase_rag.chunking import MAX_CHUNK_LINES, WINDOW_OVERLAP, chunk_file, detect_language
from codebase_rag.text import expand_identifiers, path_words, query_terms, split_identifier

from .conftest import MODELS_PY, PAYMENTS_JS, README_MD


def test_split_identifier_handles_snake_camel_and_acronyms():
    assert split_identifier("resolve_redirects") == ["resolve", "redirects"]
    assert split_identifier("getUserName") == ["get", "user", "name"]
    assert split_identifier("HTTPAdapter") == ["http", "adapter"]
    assert split_identifier("handle_401") == ["handle", "401"]


def test_expand_identifiers_appends_word_parts():
    expanded = expand_identifiers("def rebuildAuth(self): return should_strip_auth()")
    assert "rebuild auth" in expanded
    assert "should strip auth" in expanded


def test_path_words():
    assert path_words("src/requests/sessions.py") == "src requests sessions py"


def test_query_terms_drop_stopwords_and_split_identifiers():
    terms = query_terms("How does Session.mount choose an adapter for a URL?")
    assert terms == ["session", "mount", "choose", "adapter", "url"]
    assert query_terms("what is it?") == []


def test_detect_language_skips_vendored_and_lock_files():
    assert detect_language("src/app/main.py") == "python"
    assert detect_language("web/node_modules/react/index.js") is None
    assert detect_language("package-lock.json") is None
    assert detect_language("static/app.min.js") is None
    assert detect_language("Dockerfile") == "dockerfile"
    assert detect_language("image.png") is None


def test_python_chunks_follow_the_syntax_tree():
    chunks = {(c.kind, c.symbol): c for c in chunk_file("app/models.py", MODELS_PY, "python")}
    assert ("method", "Order.total") in chunks
    assert ("function", "apply_discount") in chunks
    assert ("module", None) in chunks  # imports and TAX_RATE

    header = chunks[("class", "Order")]
    assert header.content.startswith("class Order:")
    assert 'currency = "INR"' in header.content

    # Decorators and the comment right above a method belong to that method.
    as_json = chunks[("method", "Order.as_json")]
    assert as_json.content.splitlines()[0].strip() == "# Serialise for the API layer."
    assert "@property" in as_json.content

    lines = MODELS_PY.splitlines()
    for chunk in chunks.values():
        assert chunk.content == "\n".join(lines[chunk.start_line - 1 : chunk.end_line])


def test_long_definitions_become_overlapping_windows():
    body = "\n".join(f"    x{i} = {i}" for i in range(150))
    source = f"def big():\n{body}\n    return x0\n"
    windows = chunk_file("big.py", source, "python")
    assert len(windows) > 1
    assert all(w.symbol == "big" for w in windows)
    assert all(w.end_line - w.start_line + 1 <= MAX_CHUNK_LINES for w in windows)
    for first, second in zip(windows, windows[1:], strict=False):
        assert second.start_line == first.end_line - WINDOW_OVERLAP + 1
    assert windows[-1].end_line == len(source.splitlines())


def test_markdown_is_split_by_heading_with_breadcrumbs():
    sections = chunk_file("README.md", README_MD, "markdown")
    symbols = [c.symbol for c in sections]
    assert symbols == ["Shop", "Shop > Payments", "Shop > Orders"]


def test_other_languages_split_at_top_level_definitions():
    chunks = chunk_file("app/payments.js", PAYMENTS_JS, "javascript")
    assert chunks[0].symbol == "chargeCard"
    assert all(c.kind == "block" for c in chunks)


def test_invalid_python_falls_back_to_blocks():
    chunks = chunk_file("broken.py", "def oops(:\n    pass\n", "python")
    assert chunks and chunks[0].kind == "block"
