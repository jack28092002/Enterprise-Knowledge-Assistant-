# Demo Runbook — Enterprise Knowledge Assistant

This document tells you exactly what to run, in what order, and what to say
at each step during an interview or review. Read through it once before the
demo. The whole demo takes about 5 minutes.

---

## Prerequisites — Do This Before the Interview

These steps take time. Complete them the night before or at least 30 minutes
before the demo starts.

### Step 1 — Verify tools are installed

Open a terminal and run:

```
python --version
uv --version
ollama --version
```

All three should print version numbers. If any are missing, see the
Getting Started section in README.md.

### Step 2 — Verify the Ollama model is pulled

```
ollama list
```

You should see `llama3.2:3b` in the list. If not, pull it now (takes a few
minutes, ~2GB download):

```
ollama pull llama3.2:3b
```

### Step 3 — Install dependencies

```
cd "D:\Jack\AI Project"
uv sync
```

This creates the virtual environment and installs everything. Takes about
10 seconds if already done, 60 seconds on a fresh machine.

### Step 4 — Do a trial run

Follow the Full Demo Steps below all the way through at least once before
the interview so you know the expected timings on your machine.

---

## Full Demo Steps

### Terminal Layout

You need **three terminal windows** open side by side:

| Terminal | What runs there |
|---|---|
| Terminal 1 | Ollama server |
| Terminal 2 | FastAPI backend |
| Terminal 3 | Commands / eval runner |

---

### STEP 1 — Verify Ollama Is Running

Ollama installs itself as a Windows background service and starts automatically
on boot. Check it is running with:

```
ollama list
```

You should see `llama3.2:3b` in the list. If you do, **skip to Step 2** —
Ollama is already ready.

If the list is empty or the command fails, start Ollama manually in **Terminal 1**:

```
ollama serve
```

If you see `bind: Only one usage of each socket address`, that is fine —
it means Ollama is already running. Close Terminal 1 and move on.

> **What to say:** "Ollama is the local LLM runtime. It serves llama3.2:3b
> on my machine for free, with no API key. The interface is OpenAI-compatible
> so swapping to AWS Bedrock in production is a one-class change."

---

### STEP 2 — Start the FastAPI Backend

In **Terminal 2**, run:

```
cd "D:\Jack\AI Project"
uv run uvicorn eka.api.main:app --reload
```

Expected output (last few lines):
```
INFO     Started server process
INFO     Application startup complete
INFO     Uvicorn running on http://0.0.0.0:8000
```

Leave this running. Do not close it.

> **What to say:** "The backend is a FastAPI application. It exposes three
> endpoints: GET /health, POST /ingest, and POST /query. FastAPI generates
> interactive documentation automatically — I'll show you that in a moment."

---

### STEP 3 — Show the Auto-Generated API Docs (30 seconds)

Open a browser and go to: **http://localhost:8000/docs**

Point out:
- The three endpoints listed (health, ingest, query)
- Click on `GET /health` → Execute → shows `{"status": "ok"}`
- "This documentation is auto-generated from the Pydantic models —
  zero extra code."

> **What to say:** "FastAPI generates this Swagger UI from the type annotations
> in the code. Every field is documented, validation rules are enforced
> automatically. This is why I chose FastAPI — it plays to my web development
> background and adds zero overhead."

---

### STEP 4 — Start the Streamlit Frontend

In **Terminal 3**, run:

```
cd "D:\Jack\AI Project"
uv run streamlit run app.py
```

The browser will open automatically at **http://localhost:8501**

You should see:
- Left sidebar: "✅ API is running" in green
- Main area: 6 question suggestion chips

> **What to say:** "The Streamlit frontend is a lightweight UI that talks to
> the FastAPI backend over HTTP. In production this would be a proper React
> app, but for a demo Streamlit gives us a polished interface in about 100
> lines of code."

---

### STEP 5 — Ingest the Documents

In the **Streamlit sidebar**, click **▶ Run Ingest**.

Expected output after 30–90 seconds:
```
✅ Done! 4 document(s), ~80 chunks stored.
```

> **What to say:** "Ingest loads all the files from data/raw/ — right now
> we have four documents: a policy guide, HR handbook, IT security policy,
> and product manual. Each document is split into 512-character chunks with
> 50-character overlap, embedded into 384-dimensional vectors using
> HuggingFace's all-MiniLM-L6-v2 model, and stored in LanceDB.
>
> The upsert is idempotent — if I run ingest again, it overwrites existing
> chunks rather than creating duplicates. That's because each chunk has a
> deterministic ID: source filename + page number + chunk index."

**Timings to expect:**
- First run: 30–90 seconds (embedding model loads, then processes ~80 chunks)
- Subsequent runs: 10–20 seconds (model already in memory)

---

### STEP 6 — Ask the First Question (Live Demo)

Click the suggestion chip:
> **"What is the return policy for enterprise license holders?"**

Wait for the answer (~5–20 seconds depending on Ollama speed).

Point out in the response:
1. The answer card — grounded, specific ("60 days")
2. The metrics column — response time, number of sources, top relevance score
3. The source citations — expand `[1] sample.md` to show the exact chunk text
4. The relevance score colour — green means high confidence

> **What to say:** "The answer says '60 days' and cites source [1] which is
> sample.md, page 0. I can expand it and show exactly what text the LLM used
> to generate that answer. Nothing is hallucinated — the answer is grounded
> in the retrieved context. If the document doesn't contain an answer, the
> system says 'I could not find an answer in the provided documents' rather
> than guessing."

---

### STEP 7 — Ask a Cross-Document Question (Shows Retrieval Power)

Type this question manually:
> **"What is the minimum password length and how does it relate to the security incident reporting timeframe?"**

This is a good demo question because:
- It spans two sections of `it_security_policy.md`
- It shows the LLM synthesising across multiple retrieved chunks
- It demonstrates that top_k=4 brings in context from different parts of the doc

> **What to say:** "This question isn't in any document verbatim — the system
> has to retrieve the relevant chunks from different sections and synthesise
> an answer. That's the core value of RAG: semantic search finds content by
> meaning, not keyword matching."

---

### STEP 8 — Ask a Question That Spans Documents (Optional, if time allows)

Type:
> **"How many days in advance do I need to request annual leave, and what happens if I lose my company device on the same day?"**

This retrieves from both `hr_handbook.md` and `it_security_policy.md`.

> **What to say:** "Notice that the sources include chunks from two different
> documents. The retriever found the most relevant chunks regardless of which
> file they came from. In a real deployment, this knowledge base would contain
> hundreds of documents — the query latency stays the same."

---

### STEP 9 — Run the Evaluation (Quantitative Quality Score)

Switch to **Terminal 3** and run:

```
cd "D:\Jack\AI Project"
uv run python -m eka.evaluation.run
```

Expected output (retrieval-only, takes ~10 seconds):
```
  Loading Q&A pairs from: evaluation\test_qa_pairs.json
  Loaded 20 test pair(s)

  Vector store: 80 chunks in 'eka_documents'
  ...

  ══════════════════════════════════════════════════════════════════
  RETRIEVAL EVALUATION
  ══════════════════════════════════════════════════════════════════

  ✓  What is the return window for standard customers?
  ✓  How long does it take to process a refund?
  ...

  ─────────────────────────────────────────────────────────────────
  Retrieval Hit Rate: 85.0%  (17/20 questions retrieved the expected source)
  ─────────────────────────────────────────────────────────────────
```

> **What to say:** "This is my evaluation layer. I have 20 ground-truth
> question-answer pairs — one for each key fact across the four documents.
> The retrieval hit rate tells me: for what percentage of questions does the
> system fetch the correct source document in the top-4 results?
>
> I deliberately separated retrieval evaluation from generation evaluation.
> Retrieval runs in about 10 seconds with no LLM. If the hit rate drops after
> I change the chunk size or embedding model, I know the problem is in the
> retrieval layer before I've spent 2 minutes waiting for LLM responses.
>
> This is the kind of evaluation discipline that makes a RAG system
> maintainable, not just a demo."

---

## Talking Points for Common Follow-Up Questions

**"What if Ollama is slow?"**
"On a laptop CPU, llama3.2:3b takes 5–20 seconds per query. In production
I'd use AWS Bedrock where latency is predictable and GPU-backed. The
`OllamaProvider` and `BedrockProvider` implement the same `LLMProvider`
interface — swapping is one environment variable change."

**"How would you scale this?"**
"The three components that don't scale at millions of documents are: LanceDB
(flat scan → switch to Pinecone), Ollama (single machine → Bedrock), and
sequential ingestion (→ async workers). Each is isolated behind an interface,
so each is independently replaceable."

**"Why not just use ChatGPT with file upload?"**
"Two reasons: privacy — your documents never leave your infrastructure —
and control. I can tune every parameter: chunk size, overlap, top_k, the
prompt template. I can run evaluation on every change. With ChatGPT's file
upload you get a black box."

**"What's the weakest part of the current system?"**
"Honest answer: retrieval quality for multi-hop questions. If the answer
requires synthesising facts from three different sections, I might miss the
third one because top_k=4 doesn't always surface all relevant chunks. The
fix is hybrid retrieval — BM25 keyword search combined with vector search —
which I've documented as the next extension."

---

## Stopping the Demo

Close in this order:

1. Press `Ctrl+C` in **Terminal 3** (Streamlit)
2. Press `Ctrl+C` in **Terminal 2** (FastAPI)
3. Press `Ctrl+C` in **Terminal 1** (Ollama)

The LanceDB vector store is saved to `data/vectordb/` on disk. Next time
you start the backend, the knowledge base is already there — no need to
re-ingest unless you add new documents.

---

## Quick Reference — All Commands

```bash
# Terminal 1 — Ollama (skip if already running — check with: ollama list)
ollama serve

# Terminal 2 — FastAPI backend
cd "D:\Jack\AI Project"
uv run uvicorn eka.api.main:app --reload

# Terminal 3 — Streamlit frontend
cd "D:\Jack\AI Project"
uv run streamlit run app.py

# Terminal 3 — Evaluation (after ingest)
uv run python -m eka.evaluation.run

# Terminal 3 — Run tests
uv run pytest tests/ -m "not slow" -q

# Check API health directly
curl http://localhost:8000/health

# Trigger ingest via curl (alternative to Streamlit button)
curl -X POST http://localhost:8000/ingest

# Ask a question via curl (alternative to Streamlit UI)
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" -d "{\"question\": \"What is the return policy?\"}"
```

---

## Key Facts to Remember

| Metric | Value |
|---|---|
| Documents | 4 (sample.md, hr_handbook.md, it_security_policy.md, product_manual.md) |
| Total chunks | ~80 |
| Embedding model | all-MiniLM-L6-v2 · 384-dim · free · local |
| LLM | llama3.2:3b · Ollama · free · local · ~2GB |
| Chunk size | 512 chars / 50 overlap |
| Top-K | 4 chunks per query |
| Eval pairs | 20 ground-truth Q&A pairs |
| Tests | 147 passing |
| API docs | http://localhost:8000/docs |
| Streamlit UI | http://localhost:8501 |
