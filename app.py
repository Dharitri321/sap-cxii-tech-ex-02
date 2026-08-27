"""
Order ETL Microservice — FastAPI application
============================================
Parts covered:
  Part 2  : /healthz, /orders/customer/{id}, /orders/stats, /orders/recent
  Part 4a : POST /orders/ask   — NL → SQL via LLM
  Part 4b : GET  /orders/semantic_search — embedding + FAISS search
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
from collections import Counter
from contextlib import asynccontextmanager, contextmanager
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import faiss
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

# ── Configuration ──────────────────────────────────────────────────────────────
DB_PATH = Path(os.getenv("DB_PATH", "orders.db"))
TABLE_NAME = "orders"

# Part 4a — LLM provider selection
# We use OpenAI's `gpt-4o-mini` (chat-completions API):
#   • Very capable at NL→SQL with schema context
#   • Low latency & cost for single-shot queries
#   • Widely available and well-documented
# Override with OPENAI_API_KEY / OPENAI_MODEL env vars.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Part 4b — embedding model
# We use "all-MiniLM-L6-v2" from sentence-transformers:
#   • Designed for short sentences / structured records
#   • 384-dim embeddings, fast CPU inference
#   • Excellent semantic similarity on product/order text
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

log = logging.getLogger("app")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ── DB schema (used in LLM system prompt) ─────────────────────────────────────
SCHEMA_DESCRIPTION = """
Table: orders
Columns:
  order_id    TEXT     — unique order identifier
  customer_id TEXT     — alphanumeric customer identifier
  order_date  TEXT     — ISO 8601 date (YYYY-MM-DD)
  amount      REAL     — original order amount (may be 0 if unknown)
  currency    TEXT     — original currency: USD or EUR
  amount_usd  REAL     — amount converted to USD (1 EUR = 1.1 USD)
""".strip()

# ── LLM system prompt ──────────────────────────────────────────────────────────
NL_SQL_SYSTEM_PROMPT = f"""
You are a SQL expert for a SQLite database that contains customer order data.
Generate valid SQLite-compatible SQL SELECT queries only.
Do NOT use DDL (CREATE, DROP, ALTER) or DML (INSERT, UPDATE, DELETE).
Return ONLY the SQL statement — no explanation, no markdown fences, no commentary.

Database schema:
{SCHEMA_DESCRIPTION}

Rules:
- Use the table name "orders" exactly.
- Date comparisons must use ISO strings, e.g. date('now', '-30 days').
- If the question cannot be answered from the schema (e.g. asks about products,
  categories, or fields that do not exist), reply with exactly:
  UNSUPPORTED: <one-line reason>
""".strip()

# ── Lifespan ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ARG001
    """
    Build the FAISS index on startup; nothing special on shutdown.

    Any exception inside this block is caught and logged so that uvicorn
    always finishes startup and the Swagger UI / all other endpoints remain
    available even when the embedding backend is unavailable.
    """
    if DB_PATH.exists():
        try:
            rebuild_faiss_index()
        except Exception as exc:
            log.warning(
                "FAISS index build failed at startup (%s). "
                "Semantic search will be unavailable until the index is rebuilt. "
                "All other endpoints are unaffected.",
                exc,
            )
    else:
        log.warning(
            "DB not found at startup (%s); run 'python etl.py load <csv>'", DB_PATH
        )
    yield  # application runs here — always reached


# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(title="Order ETL Service", version="1.0.0", lifespan=lifespan)

# ── DB helper ─────────────────────────────────────────────────────────────────

@contextmanager
def get_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def _rows_to_list(rows) -> list[dict]:
    return [dict(row) for row in rows]


# ── Part 4b — FAISS index (module-level state) ─────────────────────────────────
_embedding_model: Any = None
_faiss_index: faiss.IndexFlatIP | None = None   # inner-product == cosine after L2-norm
_faiss_records: list[dict] = []                 # parallel list of order dicts
_faiss_lock = threading.RLock()


def _sentence_transformers_safe() -> bool:
    """
    Return True only if the torch/NumPy bridge is actually functional.

    Version-number checks are unreliable: torch 2.2.2 + NumPy 2.0.2 on
    macOS Python 3.9 reports correct versions yet the C-level numpy bridge
    inside torch is broken (``_ARRAY_API`` mismatch), causing
    ``RuntimeError: Numpy is not available`` whenever a tensor is cast to
    a numpy array — which sentence-transformers does on every ``encode()``
    call.

    The only reliable test is a live round-trip probe: create a tiny tensor
    and call ``.numpy()`` on it.  If that raises *any* exception (RuntimeError,
    SystemError, or anything else), sentence-transformers will also fail.
    """
    try:
        import torch  # type: ignore
        _ = torch.tensor([1.0]).numpy()  # live numpy-bridge probe
        return True
    except Exception:
        return False


def _get_embedding_model() -> Any:
    """
    Return an embedding callable with an `.encode(texts) -> np.ndarray` interface.

    Preference order:
      1. sentence-transformers (if installed and loadable)
      2. scikit-learn TfidfVectorizer (pure Cython, no torch)
      3. Minimal feature-hashing fallback (zero external deps beyond numpy/faiss)

    This lazy, fallback chain prevents crashes in environments where
    sentence-transformers/torch are incompatible with the installed NumPy
    (e.g. torch < 2.0 + NumPy 2.x on macOS Python 3.9).
    """
    global _embedding_model
    if _embedding_model is not None:
        return _embedding_model

    # ── Attempt 1: sentence-transformers ─────────────────────────────────────
    if _sentence_transformers_safe():
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            log.info("Loading embedding model: %s", EMBEDDING_MODEL_NAME)
            _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
            return _embedding_model
        except Exception as exc:
            log.warning("sentence-transformers unavailable (%s); trying fallback.", exc)
    else:
        log.warning(
            "Skipping sentence-transformers: torch numpy-bridge probe failed "
            "(torch tensor.numpy() raised an exception — likely a torch/NumPy ABI mismatch). "
            "Using fallback embedding."
        )

    # ── Attempt 2: scikit-learn TfidfVectorizer ──────────────────────────────
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
        import numpy as np

        class SklearnTfidfEmbedding:
            """Wraps TfidfVectorizer to expose a sentence-transformers-like .encode()."""

            def __init__(self) -> None:
                self._vec = TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=1,
                    dtype=np.float32,
                )
                self._fitted = False

            def encode(self, texts, convert_to_numpy=True, show_progress_bar=False):
                if not self._fitted:
                    self._vec.fit(texts)
                    self._fitted = True
                mat = self._vec.transform(texts)
                dense = mat.toarray().astype(np.float32)
                return dense

        log.info("Using sklearn TfidfVectorizer embedding fallback.")
        _embedding_model = SklearnTfidfEmbedding()
        return _embedding_model
    except ImportError:
        pass

    # ── Attempt 3: pure-Python feature-hashing ───────────────────────────────
    log.warning("sklearn unavailable; using pure-Python hash embedding fallback.")

    class HashEmbedding:
        """Deterministic dense embedding via feature hashing (zero extra deps)."""

        def __init__(self, dim: int = 256) -> None:
            self._dim = dim

        def _tokenize(self, text: str) -> list[str]:
            return text.lower().split()

        def encode(self, texts, convert_to_numpy=True, show_progress_bar=False):
            import numpy as np
            vecs = np.zeros((len(texts), self._dim), dtype=np.float32)
            for i, text in enumerate(texts):
                for word in self._tokenize(text):
                    idx = abs(hash(word)) % self._dim
                    vecs[i, idx] += 1.0
                norm = np.linalg.norm(vecs[i])
                if norm > 0:
                    vecs[i] /= norm
            return vecs

    _embedding_model = HashEmbedding()
    return _embedding_model


def _order_to_text(row: dict) -> str:
    """Convert an order record to a short descriptive string for embedding."""
    return (
        f"customer {row['customer_id']}, "
        f"${row['amount_usd']:.2f} USD, "
        f"{row['order_date']}"
    )


def rebuild_faiss_index() -> None:
    """
    (Re)build the FAISS index from the current DB contents.
    Called at startup and after ETL loads new data.

    Concurrency note: we build under a lock so in-flight requests finish
    against the old index, then atomically swap to the new one.
    A production system should use a read-write lock or blue/green indexes.
    """
    log.info("Rebuilding FAISS index …")
    with get_db() as conn:
        rows = _rows_to_list(conn.execute(f"SELECT * FROM {TABLE_NAME}").fetchall())

    if not rows:
        log.warning("No rows found; FAISS index will be empty.")
        return

    model = _get_embedding_model()
    texts = [_order_to_text(r) for r in rows]
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    # L2-normalise so inner-product == cosine similarity
    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    with _faiss_lock:
        global _faiss_index, _faiss_records
        _faiss_index = index
        _faiss_records = rows

    log.info("FAISS index built: %d vectors, dim=%d", len(rows), dim)


# ── Part 2 endpoints ───────────────────────────────────────────────────────────

@app.get("/healthz")
def healthz():
    return "ok"


@app.get("/orders/customer/{customer_id}")
def orders_by_customer(customer_id: str):
    with get_db() as conn:
        rows = conn.execute(
            f"SELECT * FROM {TABLE_NAME} WHERE customer_id = ?",
            (customer_id,),
        ).fetchall()
    if not rows:
        raise HTTPException(status_code=404, detail=f"No orders for customer '{customer_id}'")
    return _rows_to_list(rows)


@app.get("/orders/stats")
def orders_stats():
    with get_db() as conn:
        row = conn.execute(
            f"SELECT SUM(amount_usd), AVG(amount_usd) FROM {TABLE_NAME}"
        ).fetchone()
        opd_rows = conn.execute(
            f"SELECT order_date, COUNT(*) as cnt FROM {TABLE_NAME} GROUP BY order_date"
        ).fetchall()

    total_revenue = round(row[0] or 0.0, 2)
    avg_order_value = round(row[1] or 0.0, 2)
    orders_per_day = {r["order_date"]: r["cnt"] for r in opd_rows}

    return {
        "total_revenue": total_revenue,
        "avg_order_value": avg_order_value,
        "orders_per_day": orders_per_day,
    }


@app.get("/orders/recent")
def orders_recent(days: int = Query(default=7, ge=1, description="Number of past days")):
    cutoff = (date.today() - timedelta(days=days)).isoformat()
    with get_db() as conn:
        rows = conn.execute(
            f"SELECT * FROM {TABLE_NAME} WHERE order_date >= ?",
            (cutoff,),
        ).fetchall()
    return _rows_to_list(rows)


# ── Part 4a — NL → SQL endpoint ────────────────────────────────────────────────

class AskRequest(BaseModel):
    question: str


def _call_openai(messages: list[dict]) -> tuple[str, int]:
    """
    Call OpenAI chat completions and return (content, total_tokens).
    Raises RuntimeError if the API key is not configured.
    """
    if not OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Export it as an environment variable."
        )
    try:
        from openai import OpenAI  # type: ignore
    except ImportError as exc:
        raise RuntimeError("openai package not installed. Run: pip install openai") from exc

    client = OpenAI(api_key=OPENAI_API_KEY)
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=messages,
        temperature=0,
    )
    content = response.choices[0].message.content.strip()
    tokens = response.usage.total_tokens
    return content, tokens


def _execute_sql(sql: str) -> list[dict]:
    with get_db() as conn:
        rows = conn.execute(sql).fetchall()
    return _rows_to_list(rows)


@app.post("/orders/ask")
def orders_ask(body: AskRequest):
    """
    Convert a natural-language question to SQL using an LLM, execute it,
    and return a structured answer.

    Retry loop: if the first SQL execution raises an error, the error is
    appended to the prompt and the LLM is asked once more.
    """
    question = body.question.strip()
    log.info("[ask] question: %s", question)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": NL_SQL_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    # ── Attempt 1 ──────────────────────────────────────────────────────────────
    try:
        sql, tokens = _call_openai(messages)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    log.info("[ask] generated SQL (attempt 1): %s | tokens: %d", sql, tokens)

    if sql.upper().startswith("UNSUPPORTED:"):
        reason = sql[len("UNSUPPORTED:"):].strip()
        raise HTTPException(
            status_code=400,
            detail=f"Question cannot be answered from the available schema: {reason}",
        )

    # ── Execute attempt 1 ─────────────────────────────────────────────────────
    exec_error: str | None = None
    rows: list[dict] = []
    try:
        rows = _execute_sql(sql)
    except Exception as exc:
        exec_error = str(exc)
        log.warning("[ask] SQL error (attempt 1): %s", exec_error)

    # ── Retry if execution failed ─────────────────────────────────────────────
    if exec_error:
        bad_sql = sql
        messages.append({"role": "assistant", "content": bad_sql})
        messages.append({
            "role": "user",
            "content": (
                f"The SQL you generated caused this error:\n{exec_error}\n\n"
                "Please fix the SQL and return only the corrected SELECT statement."
            ),
        })

        try:
            sql, tokens2 = _call_openai(messages)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

        tokens += tokens2
        log.info("[ask] corrected SQL (attempt 2): %s | total tokens: %d", sql, tokens)

        if sql.upper().startswith("UNSUPPORTED:"):
            reason = sql[len("UNSUPPORTED:"):].strip()
            raise HTTPException(
                status_code=400,
                detail=f"Question cannot be answered from the available schema: {reason}",
            )

        try:
            rows = _execute_sql(sql)
        except Exception as exc2:
            raise HTTPException(
                status_code=400,
                detail=f"SQL execution failed after retry: {exc2}",
            )

    # ── Build answer ──────────────────────────────────────────────────────────
    if not rows:
        answer = "No matching orders found."
    elif len(rows) == 1 and len(rows[0]) == 1:
        # Single scalar result — e.g. SUM or COUNT
        key, value = next(iter(rows[0].items()))
        if isinstance(value, float):
            value = f"${value:,.2f}"
        answer = f"{key}: {value}"
    else:
        answer = f"Found {len(rows)} order(s)."

    return {
        "answer": answer,
        "sql_used": sql,
        "rows": rows,
    }


# ── Part 4b — Semantic search endpoint ────────────────────────────────────────

@app.get("/orders/semantic_search")
def semantic_search(
    q: str = Query(..., description="Free-text search query"),
    top_k: int = Query(default=5, ge=1, le=100),
):
    """
    Embed the free-text query and return the top-k most similar orders
    by cosine similarity to their stored embeddings.
    """
    with _faiss_lock:
        index = _faiss_index
        records = _faiss_records

    if index is None or len(records) == 0:
        raise HTTPException(
            status_code=503,
            detail="Semantic index not ready. Run 'python etl.py load <csv>' first.",
        )

    model = _get_embedding_model()
    q_vec = model.encode([q], convert_to_numpy=True)
    faiss.normalize_L2(q_vec)

    k = min(top_k, len(records))
    distances, indices = index.search(q_vec, k)

    results = []
    for score, idx in zip(distances[0], indices[0]):
        if idx < 0:
            continue
        rec = dict(records[idx])
        rec["score"] = round(float(score), 4)
        results.append(rec)

    return results
