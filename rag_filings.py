"""PDF filing text extraction, pgvector/keyword retrieval, and citation-guarded RAG Q&A."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re

from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from pypdf import PdfReader

DEFAULT_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
DEFAULT_CHAT_MODEL = "gemini-3.5-flash-lite"
EMBED_DIM = 768

SYSTEM_INSTRUCTION = (
    "You are an educational financial filing analyst. Answer ONLY using the supplied filing excerpts. "
    "Quote exact short phrases along with their page numbers in citations. "
    "If the excerpts lack sufficient evidence to answer the question, set grounded=False, return an empty "
    "citations list, and state clearly what is missing. Never invent numbers or give buy/sell advice."
)

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "what", "when", "where",
    "which", "who", "how", "are", "was", "were", "has", "have", "had", "does",
    "did", "can", "could", "will", "would", "into", "about", "there", "their",
    "they", "them", "been", "being", "than", "then", "also", "any", "all",
    "not", "but", "you", "your", "our",
}


class RagCitation(BaseModel):
    page: int = Field(description="1-indexed page number from the supplied excerpts")
    quote: str = Field(description="Short verbatim phrase from that page supporting the answer")


class RagAnswer(BaseModel):
    answer: str = Field(description="Concise answer grounded strictly in the supplied excerpts")
    grounded: bool = Field(description="True only if supported directly by the supplied excerpts")
    citations: list[RagCitation] = Field(description="Exact short quotes with matching page numbers")


def extract_pdf_pages(pdf_source) -> list[dict]:
    """Extract cleaned, non-empty pages from a PDF bytes buffer, path, or stream."""
    if isinstance(pdf_source, (bytes, bytearray)):
        stream = io.BytesIO(bytes(pdf_source))
        reader = PdfReader(stream)
    else:
        if hasattr(pdf_source, "seek"):
            pdf_source.seek(0)
        reader = PdfReader(pdf_source)

    pages: list[dict] = []
    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = re.sub(r"\s+", " ", raw_text).strip()
        if cleaned:
            pages.append({"page": page_num, "text": cleaned})

    if not pages:
        raise ValueError("No readable text pages found in PDF.")
    return pages


def chunk_pages(pages: list[dict], chunk_size: int = 1000, overlap: int = 150) -> list[dict]:
    """Split each page independently on word boundaries with sliding word overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size.")

    chunks: list[dict] = []
    chunk_index = 0
    for page_item in pages:
        page_num = int(page_item["page"])
        words = str(page_item.get("text", "")).split()
        if not words:
            continue
        start_idx = 0
        while start_idx < len(words):
            end_idx = start_idx
            cur_len = 0
            while end_idx < len(words):
                word = words[end_idx]
                add_len = len(word) + (1 if end_idx > start_idx else 0)
                if end_idx > start_idx and cur_len + add_len > chunk_size:
                    break
                cur_len += add_len
                end_idx += 1

            chunks.append(
                {
                    "chunk_index": chunk_index,
                    "page": page_num,
                    "content": " ".join(words[start_idx:end_idx]),
                }
            )
            chunk_index += 1
            if end_idx >= len(words):
                break

            back_len = 0
            next_start = end_idx
            while next_start > start_idx + 1:
                w_len = len(words[next_start - 1]) + (1 if next_start < end_idx else 0)
                if back_len + w_len > overlap:
                    break
                back_len += w_len
                next_start -= 1
            start_idx = max(next_start, start_idx + 1)

    return chunks


def format_vector_literal(vec: list[float]) -> str:
    """Validate finite numeric entries and format a pgvector literal string."""
    if not vec:
        raise ValueError("Embedding vector must not be empty.")
    formatted: list[str] = []
    for item in vec:
        if isinstance(item, bool):
            raise ValueError("Embedding vector values must be numeric, not bool.")
        val = float(item)
        if not math.isfinite(val):
            raise ValueError("Embedding vector contains non-finite value (NaN or Inf).")
        formatted.append(f"{val:.8f}")
    return "[" + ",".join(formatted) + "]"


def init_rag_schema(conn, embed_dim: int = EMBED_DIM) -> None:
    """Create pgvector extension and filing_documents / filing_chunks tables."""
    dim = int(embed_dim)
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS filing_documents (
                id BIGSERIAL PRIMARY KEY,
                ticker TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                page_count INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                uploaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                UNIQUE (ticker, file_hash)
            );
            """
        )
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS filing_chunks (
                id BIGSERIAL PRIMARY KEY,
                doc_id BIGINT NOT NULL REFERENCES filing_documents(id) ON DELETE CASCADE,
                ticker TEXT NOT NULL,
                page_number INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                embedding vector({dim}) NOT NULL
            );
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_filing_chunks_doc_id ON filing_chunks(doc_id);")
    conn.commit()


def embed_texts(
    texts: list[str],
    api_key: str | None = None,
    model: str = DEFAULT_EMBED_MODEL,
    output_dim: int = EMBED_DIM,
    batch_size: int = 20,
    client=None,
) -> list[list[float]]:
    """Embed texts in batches via Gemini Embeddings API."""
    if not texts:
        return []

    resolved_key = api_key or os.getenv("GEMINI_API_KEY")
    if client is None and not resolved_key:
        raise ValueError("No GEMINI_API_KEY set")

    local_client = False
    if client is None:
        client = genai.Client(api_key=resolved_key)
        local_client = True

    try:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = client.models.embed_content(
                model=model,
                contents=batch,
                config=types.EmbedContentConfig(output_dimensionality=output_dim),
            )
            embs = getattr(response, "embeddings", None) or []
            if len(embs) != len(batch):
                raise ValueError(f"Expected {len(batch)} embeddings, received {len(embs)}.")
            for emb in embs:
                vals = [float(x) for x in emb.values]
                if len(vals) != output_dim:
                    raise ValueError(f"Expected {output_dim}-dim embedding, got {len(vals)}.")
                vectors.append(vals)
        return vectors
    finally:
        if local_client and client is not None and hasattr(client, "close"):
            try:
                client.close()
            except Exception:
                pass


def store_filing_chunks(
    conn,
    ticker: str,
    filename: str,
    file_bytes: bytes,
    chunks: list[dict],
    embeddings: list[list[float]],
) -> dict:
    """Persist filing metadata and pgvector chunks, skipping duplicate file hashes."""
    if not chunks or len(chunks) != len(embeddings):
        raise ValueError("Chunks must be non-empty and match embeddings length.")

    clean_ticker = str(ticker).strip().upper() or "CSV"
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    page_count = len({int(c["page"]) for c in chunks})

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO filing_documents (ticker, filename, file_hash, page_count, chunk_count)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (ticker, file_hash) DO NOTHING
            RETURNING id;
            """,
            (clean_ticker, str(filename), file_hash, page_count, len(chunks)),
        )
        row = cur.fetchone()
        if row is None:
            conn.commit()
            return {
                "status": "duplicate_skipped",
                "doc_id": None,
                "file_hash": file_hash,
                "chunk_count": 0,
            }

        doc_id = row[0]
        for chunk, emb in zip(chunks, embeddings):
            cur.execute(
                """
                INSERT INTO filing_chunks (doc_id, ticker, page_number, chunk_index, content, embedding)
                VALUES (%s, %s, %s, %s, %s, %s::vector);
                """,
                (
                    doc_id,
                    clean_ticker,
                    int(chunk["page"]),
                    int(chunk["chunk_index"]),
                    str(chunk["content"]),
                    format_vector_literal(emb),
                ),
            )
    conn.commit()
    return {
        "status": "indexed",
        "doc_id": doc_id,
        "file_hash": file_hash,
        "chunk_count": len(chunks),
    }


def list_filings(conn, ticker: str | None = None) -> list[dict]:
    """List indexed filings ordered newest first."""
    cols = ["id", "ticker", "filename", "file_hash", "page_count", "chunk_count", "uploaded_at"]
    cols_sql = ", ".join(cols)
    with conn.cursor() as cur:
        if ticker and str(ticker).strip():
            cur.execute(
                f"SELECT {cols_sql} FROM filing_documents WHERE ticker = %s ORDER BY uploaded_at DESC, id DESC;",
                (str(ticker).strip().upper(),),
            )
        else:
            cur.execute(f"SELECT {cols_sql} FROM filing_documents ORDER BY uploaded_at DESC, id DESC;")
        rows = cur.fetchall()
    return [dict(zip(cols, row)) for row in rows]


def retrieve_similar_chunks(
    conn, doc_id: int, query_embedding: list[float], top_k: int = 4
) -> list[dict]:
    """Retrieve top-k chunks by pgvector cosine similarity."""
    vec_literal = format_vector_literal(query_embedding)
    sql = (
        "SELECT page_number, chunk_index, content, 1 - (embedding <=> %s::vector) AS similarity "
        "FROM filing_chunks WHERE doc_id = %s ORDER BY embedding <=> %s::vector LIMIT %s;"
    )
    with conn.cursor() as cur:
        cur.execute(sql, (vec_literal, int(doc_id), vec_literal, int(top_k)))
        rows = cur.fetchall()
    return [
        {
            "page": int(r[0]),
            "chunk_index": int(r[1]),
            "content": str(r[2]),
            "similarity": float(r[3]),
        }
        for r in rows
    ]


def retrieve_chunks_keyword(chunks: list[dict], question: str, top_k: int = 4) -> list[dict]:
    """Offline keyword-overlap retrieval fallback for in-memory chunks."""
    if not chunks or not str(question).strip():
        return []
    raw_tokens = re.findall(r"[a-z0-9]+", question.lower())
    q_tokens = {t for t in raw_tokens if len(t) >= 3 and t not in STOPWORDS}
    if not q_tokens:
        q_tokens = set(raw_tokens)
    if not q_tokens:
        return []

    scored: list[dict] = []
    for chunk in chunks:
        c_tokens = set(re.findall(r"[a-z0-9]+", str(chunk.get("content", "")).lower()))
        overlap = len(q_tokens & c_tokens)
        if overlap > 0:
            scored.append(
                {
                    "page": int(chunk["page"]),
                    "chunk_index": int(chunk["chunk_index"]),
                    "content": str(chunk["content"]),
                    "similarity": float(overlap / len(q_tokens)),
                }
            )
    scored.sort(key=lambda item: (-item["similarity"], item["page"], item["chunk_index"]))
    return scored[:top_k]


def build_extractive_fallback(chunks: list[dict], reason: str) -> dict:
    """Return grounded-style snippet excerpts when Gemini is unavailable."""
    citations = [
        {"page": int(c["page"]), "quote": str(c["content"])[:220].strip()}
        for c in chunks[:3]
    ]
    if citations:
        bullet_lines = "\n".join(f'- Page {cit["page"]}: "{cit["quote"]}"' for cit in citations)
        answer = f"Matched filing excerpts (extractive fallback):\n{bullet_lines}"
    else:
        answer = "No matching filing excerpts were found."
    return {
        "source": "extractive_fallback",
        "model": None,
        "reason": reason,
        "answer": answer,
        "grounded": bool(chunks),
        "citations": citations,
        "retrieved_chunks": chunks,
    }


def answer_from_chunks(
    question: str,
    chunks: list[dict],
    ticker: str,
    api_key: str | None = None,
    model: str = DEFAULT_CHAT_MODEL,
    client=None,
) -> dict:
    """Answer a question strictly from retrieved chunks with page-citation verification."""
    if not chunks:
        return {
            "source": "no_context",
            "model": None,
            "reason": "No matching passages",
            "answer": "The uploaded filing does not contain matching passages for this question.",
            "grounded": False,
            "citations": [],
            "retrieved_chunks": [],
        }

    resolved_key = api_key or os.getenv("GEMINI_API_KEY")
    if client is None and not resolved_key:
        return build_extractive_fallback(chunks, "No GEMINI_API_KEY set")

    local_client = False
    if client is None:
        client = genai.Client(api_key=resolved_key)
        local_client = True

    try:
        payload = {"ticker": ticker, "question": question, "excerpts": chunks}
        response = client.models.generate_content(
            model=model,
            contents=json.dumps(payload),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=RagAnswer,
                max_output_tokens=2048,
            ),
        )
        raw_text = getattr(response, "text", None)
        if not raw_text or not str(raw_text).strip():
            raise ValueError("Empty response from Gemini")

        parsed = RagAnswer.model_validate_json(raw_text)
        valid_pages = {int(c["page"]) for c in chunks}
        valid_citations = [
            {"page": int(cit.page), "quote": str(cit.quote).strip()}
            for cit in parsed.citations
            if int(cit.page) in valid_pages and str(cit.quote).strip()
        ]

        grounded = bool(parsed.grounded)
        answer_text = parsed.answer.strip()
        if grounded and not valid_citations:
            grounded = False
            answer_text = (
                f"{answer_text}\n\n"
                "Note: No verifiable page citations matched the retrieved filing excerpts."
            )
        elif not grounded:
            valid_citations = []

        return {
            "source": "gemini",
            "model": model,
            "reason": None,
            "answer": answer_text,
            "grounded": grounded,
            "citations": valid_citations,
            "retrieved_chunks": chunks,
        }
    except Exception as exc:
        return build_extractive_fallback(chunks, f"{type(exc).__name__}: {exc}")
    finally:
        if local_client and client is not None and hasattr(client, "close"):
            try:
                client.close()
            except Exception:
                pass
