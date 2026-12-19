import json
from types import SimpleNamespace
import pytest

import rag_filings as rf
from rag_filings import (
    EMBED_DIM,
    answer_from_chunks,
    chunk_pages,
    extract_pdf_pages,
    format_vector_literal,
    retrieve_chunks_keyword,
    retrieve_similar_chunks,
    store_filing_chunks,
)


class _FakePdfPage:
    def __init__(self, text):
        self._text = text

    def extract_text(self):
        return self._text


class _FakePdfReader:
    def __init__(self, pages):
        self.pages = [_FakePdfPage(t) for t in pages]


class _FakeCursor:
    def __init__(self, fetchone_values=None, fetchall_values=None):
        self.fetchone_values = list(fetchone_values or [])
        self.fetchall_values = list(fetchall_values or [])
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, sql, params=None):
        self.executed.append((sql, params))

    def fetchone(self):
        if self.fetchone_values:
            return self.fetchone_values.pop(0)
        return None

    def fetchall(self):
        return list(self.fetchall_values)


class _FakeConn:
    def __init__(self, cursor):
        self._cursor = cursor
        self.commits = 0

    def cursor(self):
        return self._cursor

    def commit(self):
        self.commits += 1


class _FakeModels:
    def __init__(self, response_text=None, error=None):
        self._response_text = response_text
        self._error = error

    def generate_content(self, **kwargs):
        if self._error is not None:
            raise self._error
        return SimpleNamespace(text=self._response_text)


class _FakeClient:
    def __init__(self, response_text=None, error=None):
        self.models = _FakeModels(response_text=response_text, error=error)


def test_extract_pdf_pages_skips_blanks_and_preserves_page_numbers(monkeypatch):
    monkeypatch.setattr(
        rf,
        "PdfReader",
        lambda src: _FakePdfReader(["Revenue   grew\n12%.", "   \n ", "Operating margin was 31%."]),
    )
    pages = extract_pdf_pages(b"%PDF-fake")
    assert pages == [
        {"page": 1, "text": "Revenue grew 12%."},
        {"page": 3, "text": "Operating margin was 31%."},
    ]

    monkeypatch.setattr(rf, "PdfReader", lambda src: _FakePdfReader(["", "   "]))
    with pytest.raises(ValueError, match="No readable text pages"):
        extract_pdf_pages(b"%PDF-blank")


def test_chunk_pages_never_crosses_page_boundary_and_overlaps():
    p1_words = [f"alpha{i}" for i in range(40)]
    p2_words = [f"beta{i}" for i in range(25)]
    pages = [
        {"page": 1, "text": " ".join(p1_words)},
        {"page": 2, "text": " ".join(p2_words)},
    ]
    chunks = chunk_pages(pages, chunk_size=120, overlap=35)
    p1_chunks = [c for c in chunks if c["page"] == 1]
    p2_chunks = [c for c in chunks if c["page"] == 2]

    assert len(p1_chunks) >= 2
    assert all("beta" not in c["content"] for c in p1_chunks)
    assert all("alpha" not in c["content"] for c in p2_chunks)

    first_words = set(p1_chunks[0]["content"].split())
    second_words = set(p1_chunks[1]["content"].split())
    assert len(first_words & second_words) >= 1


def test_format_vector_literal_and_rejects_nan():
    assert format_vector_literal([0.1, -0.25]) == "[0.10000000,-0.25000000]"
    with pytest.raises(ValueError):
        format_vector_literal([0.1, float("nan")])
    with pytest.raises(ValueError):
        format_vector_literal([float("inf")])
    with pytest.raises(ValueError):
        format_vector_literal([])


def test_store_and_retrieve_sql_contracts():
    chunks = [{"chunk_index": 0, "page": 1, "content": "Revenue rose 15%."}]
    emb = [0.01] * EMBED_DIM

    cur_dup = _FakeCursor(fetchone_values=[None])
    conn_dup = _FakeConn(cur_dup)
    dup_res = store_filing_chunks(conn_dup, "aapl", "10k.pdf", b"same-bytes", chunks, [emb])
    assert dup_res["status"] == "duplicate_skipped"
    assert dup_res["doc_id"] is None
    assert len(cur_dup.executed) == 1

    cur_new = _FakeCursor(fetchone_values=[(9,)])
    conn_new = _FakeConn(cur_new)
    new_res = store_filing_chunks(conn_new, "aapl", "10k.pdf", b"new-bytes", chunks, [emb])
    assert new_res["status"] == "indexed"
    assert new_res["doc_id"] == 9
    assert new_res["chunk_count"] == 1
    assert "%s::vector" in cur_new.executed[1][0]

    cur_ret = _FakeCursor(fetchall_values=[(2, 3, "Margin guidance improved.", 0.89)])
    conn_ret = _FakeConn(cur_ret)
    rows = retrieve_similar_chunks(conn_ret, 9, emb, top_k=4)
    sql_ret = cur_ret.executed[0][0]
    assert "ORDER BY embedding <=> %s::vector" in sql_ret
    assert rows == [{"page": 2, "chunk_index": 3, "content": "Margin guidance improved.", "similarity": 0.89}]


def test_retrieve_chunks_keyword_ranks_relevant_page_first():
    chunks = [
        {"page": 1, "chunk_index": 0, "content": "Corporate headquarters and general revenue overview."},
        {"page": 4, "chunk_index": 1, "content": "Full-year revenue guidance was raised on strong cloud demand."},
        {"page": 7, "chunk_index": 2, "content": "Tax rate stayed unchanged during the quarter."},
    ]
    top = retrieve_chunks_keyword(chunks, "What is revenue guidance?", top_k=2)
    assert len(top) == 2
    assert top[0]["page"] == 4
    assert top[1]["page"] == 1
    assert top[0]["similarity"] == pytest.approx(1.0)
    assert top[0]["similarity"] > top[1]["similarity"] > 0.0


def test_citation_guardrail_filters_hallucinated_pages():
    chunks = [{"page": 2, "chunk_index": 0, "content": "Net revenue increased 14% year over year."}]
    mixed_json = json.dumps(
        {
            "answer": "Net revenue increased 14% year over year.",
            "grounded": True,
            "citations": [
                {"page": 2, "quote": "Net revenue increased 14% year over year."},
                {"page": 999, "quote": "Hallucinated citation."},
            ],
        }
    )
    out = answer_from_chunks(
        "How much did revenue grow?", chunks, "AAPL", client=_FakeClient(response_text=mixed_json)
    )
    assert out["source"] == "gemini"
    assert out["grounded"] is True
    assert out["citations"] == [{"page": 2, "quote": "Net revenue increased 14% year over year."}]

    all_invalid_json = json.dumps(
        {
            "answer": "Revenue grew 14%.",
            "grounded": True,
            "citations": [{"page": 999, "quote": "Nonexistent page."}],
        }
    )
    out_invalid = answer_from_chunks(
        "How much did revenue grow?", chunks, "AAPL", client=_FakeClient(response_text=all_invalid_json)
    )
    assert out_invalid["grounded"] is False
    assert out_invalid["citations"] == []


def test_missing_key_and_api_errors_fall_back_cleanly(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    chunks = [{"page": 3, "chunk_index": 0, "content": "Cash and equivalents totaled $42 billion."}]

    out_missing = answer_from_chunks("How much cash?", chunks, "AAPL", api_key=None, client=None)
    assert out_missing["source"] == "extractive_fallback"
    assert out_missing["grounded"] is True
    assert out_missing["citations"][0]["page"] == 3

    out_err = answer_from_chunks(
        "How much cash?", chunks, "AAPL", client=_FakeClient(error=RuntimeError("429"))
    )
    assert out_err["source"] == "extractive_fallback"
    assert "RuntimeError" in out_err["reason"]

    out_bad = answer_from_chunks(
        "How much cash?", chunks, "AAPL", client=_FakeClient(response_text="{bad json")
    )
    assert out_bad["source"] == "extractive_fallback"
