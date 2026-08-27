# Architecture and Design Notes

> This document covers setup instructions, implementation decisions, and the Part 4 AI architecture write-up.
> The exercise brief is in [README.md](./README.md).

---

## Table of Contents

1. [Setup and Operations](#1-setup-and-operations)
2. [ETL Pipeline Design](#2-etl-pipeline-design)
3. [Part 4a - Model Choice, System Prompt, and Retry Loop](#3-part-4a---model-choice-system-prompt-and-retry-loop)
4. [Part 4b - Embedding Model and FAISS Index](#4-part-4b---embedding-model-and-faiss-index)
5. [Part 4d - Multi-Tenant Architectural Extension](#5-part-4d---multi-tenant-architectural-extension)

---

## 1. Setup and Operations

### Prerequisites

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Run ETL

```bash
python etl.py load data/orders.csv
```

### Run API (development)

```bash
uvicorn app:app --reload --port 8000
# Swagger UI: http://localhost:8000/docs
```

### Docker

```bash
docker build -t order-etl:latest .
docker run -p 8000:8000 -e OPENAI_API_KEY=sk-... order-etl:latest
```

### Kubernetes

```bash
# Update k8s/secret.yaml with your actual OpenAI API key first
kubectl apply -f k8s/configmap.yaml
kubectl apply -f k8s/secret.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `DB_PATH` | `orders.db` | Path to the SQLite database |
| `OPENAI_API_KEY` | required for `/ask` | OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model name |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers model |

---

## 2. ETL Pipeline Design

### Date Parsing

The dataset contains four date formats observed across real rows:

| Format | Example |
|---|---|
| `YYYY-MM-DD` | `2024-09-07` |
| `YYYY/MM/DD` | `2024/05/25` |
| `DD-MM-YYYY` | `02-06-2024` |
| `DD/MM/YYYY` | `02/06/2024` |

The parser tries each format in order and returns `None` if none match. The ordering matters: `YYYY-MM-DD` goes first so unambiguous ISO dates are never accidentally read as day-first formats. Rows with a `None` date are dropped and logged as warnings.

### Data Quality Rules

| Condition | Action |
|---|---|
| Missing `order_id` or `customer_id` | Row dropped |
| `amount` is `"N/A"`, empty, or non-numeric | Set to `0.0` |
| Missing `currency` | Default to `USD` |
| `currency = EUR` | `amount_usd = amount x 1.1` |

For missing amounts, the row is kept with a zero value rather than dropped. A zero amount is visible in aggregations and signals a data quality issue without silently distorting order counts. Dropping the row would make it look like fewer orders came in that day, which is harder to spot.

For missing currency, defaulting to USD is a safe assumption because the dataset is US-originated and USD is the dominant currency across the sample.

### SQLite Schema

```sql
CREATE TABLE orders (
    order_id    TEXT,
    customer_id TEXT,
    order_date  TEXT,    -- ISO 8601
    amount      REAL,    -- original amount
    currency    TEXT,    -- USD or EUR
    amount_usd  REAL     -- converted to USD
);
CREATE INDEX idx_customer_id ON orders(customer_id);
CREATE INDEX idx_order_date  ON orders(order_date);
```

SQLite was chosen over Parquet because it lets the FastAPI layer run ad-hoc SQL queries directly, which is what Part 4a needs. There is no separate query engine required. The two indexes cover every query pattern in Part 2: customer lookup by ID and date range scans.

---

## 3. Part 4a - Model Choice, System Prompt, and Retry Loop

### Model and Provider Choice

**Model chosen: `gpt-4o-mini` via OpenAI API**

The choice of model for NL-to-SQL is not just about benchmark scores. It comes down to four practical concerns: SQL correctness, latency, cost, and how easy it is to swap out later.

**SQL correctness.** GPT-4o-mini has been fine-tuned on code and SQL tasks and handles SQLite-specific syntax reliably. It consistently uses `strftime()` for date extraction instead of MySQL-style functions like `MONTH()` which do not exist in SQLite, builds correct date comparisons against ISO strings, and generates GROUP BY and aggregation queries without inventing column names. Importantly, it also follows the refusal instruction cleanly. When a question cannot be answered from the schema, it returns the `UNSUPPORTED:` prefix as instructed rather than guessing or making up tables.

**Latency.** NL-to-SQL is user-interactive. GPT-4o-mini completes a typical turn in 300 to 700 ms including the schema context in the system prompt, which stays comfortably within a one-second response budget. The full GPT-4o model takes 1.5 to 3 seconds for the same prompt. That is still acceptable but offers no accuracy advantage for a six-column schema, so the faster model wins.

**Cost.** At roughly $0.15 per million input tokens and $0.60 per million output tokens, a typical request costs under $0.0002. This is effectively free at any realistic query volume. In an enterprise pitch, being able to show the cost per query is negligible matters.

**Vendor flexibility.** The model call goes through a single `client.chat.completions.create()` call and the model name is an environment variable. Swapping to `gpt-4o`, Azure OpenAI, a local `llama.cpp` server, or Ollama requires no code change. This is important for the multi-tenant scenario in Part 4d where different customers may require different backends.

**Alternatives considered:**

| Model | Why not chosen |
|---|---|
| `claude-3-haiku` | Comparable SQL quality but adds a second vendor SDK with no benefit at this schema size |
| `Llama 3 8B` via Ollama | Zero cloud dependency, but SQLite-specific function accuracy is lower without fine-tuning and the refusal sentinel is less reliably followed |
| `gpt-4o` full | 3 to 5 times higher cost and 2 to 4 times higher latency for no measurable gain on a six-column schema |

---

### System Prompt Template

```
You are a SQL expert for a SQLite database that contains customer order data.
Generate valid SQLite-compatible SQL SELECT queries only.
Do NOT use DDL (CREATE, DROP, ALTER) or DML (INSERT, UPDATE, DELETE).
Return ONLY the SQL statement - no explanation, no markdown fences, no commentary.

Database schema:
Table: orders
Columns:
  order_id    TEXT     - unique order identifier
  customer_id TEXT     - alphanumeric customer identifier
  order_date  TEXT     - ISO 8601 date (YYYY-MM-DD)
  amount      REAL     - original order amount (may be 0 if unknown)
  currency    TEXT     - original currency: USD or EUR
  amount_usd  REAL     - amount converted to USD (1 EUR = 1.1 USD)

Rules:
- Use the table name "orders" exactly.
- Date comparisons must use ISO strings, e.g. date('now', '-30 days').
- If the question cannot be answered from the schema (e.g. asks about products,
  categories, or fields that do not exist), reply with exactly:
  UNSUPPORTED: <one-line reason>
```


---

### Retry Loop Example

The retry is an explicit two-attempt conversation, not a silent background retry. The exact SQLite error message is forwarded to the model so it can reason about the specific failure rather than guess.

**Question asked:**
```
What is the average order value grouped by month?
```

**Attempt 1 - SQL generated:**
```sql
SELECT strftime('%Y-%m', order_date) AS month, AVG(amount_usd) AS avg_value
FROM orders
GROUP BY MONTH(order_date)
```

**Error produced:**
```
OperationalError: no such function: MONTH
```

The model used `strftime` correctly in the SELECT clause but then switched to MySQL-style `MONTH()` in the GROUP BY. This is a common dialect-confusion failure where the model knows `MONTH()` exists in SQL but does not consistently apply the SQLite constraint.

**Retry message appended:**
```
The SQL you generated caused this error:
no such function: MONTH

Please fix the SQL and return only the corrected SELECT statement.
```

**Attempt 2 - corrected SQL:**
```sql
SELECT strftime('%Y-%m', order_date) AS month, AVG(amount_usd) AS avg_value
FROM orders
GROUP BY strftime('%Y-%m', order_date)
ORDER BY month
```

**Result:** Executed successfully.

The retry loop is capped at one attempt. Empirically, if the model cannot fix its SQL given the specific error message, more turns rarely help without a fundamentally different prompt. More retries also increase latency and token cost in a way that is hard to justify for interactive queries.

---

## 4. Part 4b - Embedding Model and FAISS Index

### Embedding Model Choice

**Model chosen: `all-MiniLM-L6-v2` (sentence-transformers)**

The corpus being searched consists of very short structured strings like:

```
customer SC-20095, $9900.19 USD, 2024-09-23
customer DK-13375, $377.97 USD, 2024-09-07
```

The queries, however, are free-form natural language like "high value recent orders" or "large orders from last month". This asymmetry is the key design challenge. A keyword search would fail completely because the word "large" does not appear anywhere in the corpus. What is needed is a model that maps both the structured record text and the free-form query into the same semantic space, so that "high value" ends up close to "$9900" in the vector representation.

`all-MiniLM-L6-v2` was trained using contrastive learning on over a billion sentence pairs. That training is what produces embeddings where conceptual proximity matters more than token overlap. The model is 6 layers deep (distilled from BERT-base), produces 384-dimensional vectors, and runs comfortably on CPU in about 10ms per batch of 1000 records. The model file is around 90 MB, which keeps the Docker image lean.

A larger model like `all-mpnet-base-v2` scores better on general semantic similarity benchmarks but the extra capacity does not help much for records this short and structured. The content of a single order record can be represented well in 384 dimensions. The 2x larger embedding and 2x slower inference would add overhead without meaningfully improving search quality for this use case.

**Alternative considered:** `paraphrase-multilingual-MiniLM-L12-v2` would be useful if customer IDs or queries contained non-English text, but this dataset does not require multilingual support.

---

### FAISS Index and Concurrency

**Index type used:** `faiss.IndexFlatIP` (flat inner-product index)

All embedding vectors are L2-normalised before indexing. After normalisation, inner-product search is mathematically equivalent to cosine similarity, so the scores returned are interpretable in the range 0 to 1.

**Why exact search rather than approximate.** For around 5,000 records an exhaustive search takes about 0.2ms, which is negligible. Approximate methods like `IndexHNSWFlat` require tuning recall vs latency parameters and introduce complexity that is not justified until the corpus grows beyond roughly 500,000 records. At that scale, switching to HNSW with `M=32` provides around 95% recall at about 2ms with no training phase required.

**Memory trade-off.** A flat FAISS index holds all vectors in RAM. For the current dataset this is around 7 MB. At 50 million orders it would be around 72 GB, at which point the index would need to be sharded or switched to an approximate approach. For this exercise the flat index is the right choice because it is simple, exact, and leaves no tuning knobs to get wrong.

**Index rebuild concurrency.** The implementation builds a completely new index object in memory first, without holding any lock, so in-flight search requests continue against the old index uninterrupted. Only the final pointer swap is done under a lock, which takes microseconds. This means reads are never blocked. The only gap is that requests arriving in the window between the ETL write completing and the pointer swap completing will see slightly stale results, which is acceptable for order analytics.

The acknowledged gap in the current implementation is that two simultaneous calls to `rebuild_faiss_index()` could run concurrently. A production system would add a serialisation lock around the rebuild job. For the Kubernetes init-container deployment model, where ETL runs once before the API starts, this is not a problem in practice.

---

## 5. Part 4d - Multi-Tenant Architectural Extension

The service has three AI components: an LLM call, an embedding model, and a vector index. Scaling this to 50 enterprise customers, each with separate data residency requirements (EU in eu-west, US in us-east, KSA on a private local cloud), raises four architectural questions.

---

### 1. Tenant Isolation for the Vector Index

**Options considered:**

| Approach | Description |
|---|---|
| Shared index with namespace filtering | One index for all tenants with a per-tenant ID filter applied at query time |
| One index per tenant | Separate index per customer, stored and loaded independently |




**Decision: one index per tenant.**

The shared index approach looks simpler at first glance but has a fundamental problem: post-hoc filtering is not an isolation mechanism, it is a correctness mechanism. A bug in the filter predicate, a threading race, or a misconfigured approximate search parameter can return vectors belonging to the wrong tenant. In a system handling enterprise financial data, this is a data breach.

The practical problems compound this. In a shared index of 50 tenants with 100K records each (5 million vectors total), an approximate nearest-neighbour search needs to retrieve far more candidates than the final top-k before filtering, because most candidates belong to other tenants. This requires inflating the search parameters, which increases latency for everyone. What looks simpler in code turns out to be harder to tune in production. And when any one tenant runs an ETL job, the entire shared index has to be rebuilt, which affects all tenants during the rebuild window.

With one index per tenant, each tenant's data is stored in a namespaced location in region-local object storage and loaded into memory lazily on first request. An LRU cache with an 8 GB budget handles approximately 10 to 11 active indexes simultaneously, which covers the active minority of tenants. Rarely-active tenants incur a 50 to 500 ms cold-load penalty on cache miss, which is acceptable for the long tail of low-frequency users.

**Trade-off accepted:** Memory efficiency is traded for structural data isolation and compliance correctness. The cold-start latency for inactive tenants is a known, bounded, and mitigable cost. The compliance benefit is architectural and cannot be retrofitted after the fact.

---

### 2. LLM Backend Per Tenant

**Architecture:**

Introduce an `LLMRouter` layer between the API endpoint and the model call:

```
POST /orders/ask
        |
        v
   LLMRouter.get_client(tenant_id)
        |
        |-- tenant.llm_backend = "openai"    -> OpenAI API client
        |-- tenant.llm_backend = "anthropic"  -> Anthropic API client
        +-- tenant.llm_backend = "on-prem"    -> HTTP client -> private Llama endpoint
```

The router reads a tenant configuration object from a control-plane database and instantiates the appropriate client. The **prompt template layer is model-agnostic**: it produces a plain `messages: list[dict]` structure in the OpenAI chat format. All three backends accept this format either natively or through a thin adapter.

Key design principles:

- The system prompt (`NL_SQL_SYSTEM_PROMPT`) is defined once and injected uniformly regardless of backend. The prompt has no knowledge of which model will execute it.
- Each backend adapter implements a common interface: `complete(messages) -> (content: str, tokens: int)`.
- On-premise Llama is exposed via an OpenAI-compatible API server (either `llama.cpp --server` or `vLLM`), so the on-premise adapter code is identical to the cloud adapter with only the base URL changed.

Routing configuration lives in the tenant record in the control-plane database, not in environment variables or code. Adding a new tenant, changing their LLM provider, or rotating their API key requires only a database update. No code is deployed, no prompt is rewritten, and the change is immediately auditable and reversible.

---

### 3. PII in the NL-to-SQL Pipeline

**PII present in this schema:**

- `customer_id` (e.g., `SC-20095`) is pseudonymous under GDPR Recital 26. It is not directly identifiable but is linkable to a real person through the CRM system. GDPR treats pseudonymous data as personal data subject to processing restrictions.
- `amount_usd` is financial transaction data. Aggregated transaction patterns are sensitive under GDPR's broader interpretation and under regulations like PSD2 in the EU and SAMA in Saudi Arabia.
- The user's question itself may contain PII if a user types something like "show me orders for John Smith at Acme Corp". The LLM receives the question verbatim.

**Guardrails added before the question and schema reach the LLM:**

1. **Schema-only prompt context.** The system prompt contains only column names and types, never sample data, actual customer IDs, or example amounts. The LLM has no access to real personal data even if the entire prompt is logged by the API provider. This is the most important guardrail because it applies regardless of LLM deployment model.

2. **Inbound question sanitisation.** Before the user question is forwarded to the LLM, it passes through a PII detection step using regex patterns for known formats (email addresses, phone numbers, ID patterns) and lightweight NER to flag person and organisation names. Queries that contain prompt injection phrases like "ignore previous instructions" are rejected. Detected PII in the question is either masked or causes the request to be refused with an explanation.

3. **SQL output validation.** The SQL returned by the LLM is parsed before execution to verify it is a SELECT statement, references only the `orders` table, contains no UNION clauses that could read from other tables, and has a LIMIT applied. This guards against both malicious prompt injection and accidental full-table dumps.

4. **Audit logging.** Every NL-to-SQL request is logged with the tenant ID, user ID, sanitised question, generated SQL, token count, and whether the retry loop fired. Logs are written to an append-only audit store separate from the application log stream and retained for SOC 2 audit evidence.

**If the LLM is on-premise rather than a cloud API:**

All four guardrails still apply. The schema-only constraint is a data minimisation principle, not a network security measure: the on-premise model should not receive sample data any more than a cloud model should. Question sanitisation shifts focus from external exfiltration to insider threat. SQL validation is unchanged because the risk is query-level, not transmission-level. Audit logging becomes easier to comply with because the logs never leave the tenant's network boundary, which gives the Data Protection Officer direct custody without a cross-border transfer obligation.

The one thing that changes is the compliance burden. With a cloud LLM, a Data Processing Agreement with the model vendor is required under GDPR Article 46. For KSA customers, the prohibition on transferring personal data out of Saudi Arabia creates a hard blocker. Both of these go away with an on-premise model: data stays in the tenant's network by construction, and the compliance conversation with the customer's legal team shortens substantially.

---

### 4. Highest-Leverage Decision and Trade-off

**Decision: one FAISS index per tenant, stored in region-local object storage, loaded lazily with LRU eviction.**

This single decision resolves what would otherwise be four separate architectural problems at once.

First, data residency. By storing each tenant's index in a bucket located in their required region, the vector representation of their data never crosses a regulatory boundary. EU data stays in eu-west, KSA data stays on-prem. This is not achieved through routing logic or policy enforcement but through the storage topology itself. You cannot send data to the wrong region because the bucket it gets written to is in the right region.

Second, structural isolation. Tenant A's embeddings are not addressable from Tenant B's index because Tenant B's index simply does not contain them. This is a provable isolation property. It can be demonstrated to a security auditor by inspection of the code, not by asking them to trust a runtime filter. That distinction matters enormously in enterprise security reviews.

Third, operational independence. When Tenant A runs an ETL job and their index is rebuilt, that operation writes to Tenant A's bucket and affects only Tenant A's cached index entry. Tenant B's queries are unaffected. There is no global lock, no shared rebuild queue, and no risk of a large tenant's ETL job degrading the experience for smaller tenants.

Fourth, compliance scope reduction. When all tenant data is co-processed in a shared index, every tenant's regulatory requirements have to be applied to the entire system. With isolated per-tenant indexes, compliance can be scoped and certified per tenant or per region. This reduces the audit surface area and the cost of maintaining compliance over time.

**Trade-off accepted:** This design accepts a cold-load latency penalty for tenants whose index has been evicted from the LRU cache. When an inactive tenant sends a request, their index must be loaded from object storage before the search can run. For a 500K-order index this takes roughly 200 to 800 ms, compared to around 2 ms for a cached search. That is a real degradation.

The trade-off is accepted for three reasons. The tenants most likely to experience cold starts are low-frequency users by definition, and low-frequency users are generally not running time-critical interactive queries. The impact is also mitigable: the Kubernetes deployment's init container can pre-warm the LRU cache for the top-N tenants by recent query volume before any traffic is served, converting cold starts from a runtime surprise into a predictable deployment-time operation. And the alternative, keeping all 50 indexes in memory simultaneously, would require around 36 GB of RAM per pod, which is not a realistic pod size for a microservice and would force the entire architecture into a hard-to-scale monolithic deployment model.

The cold-start cost for the inactive long tail is a fair price for structural isolation, independent operations, and per-region compliance for everyone.
