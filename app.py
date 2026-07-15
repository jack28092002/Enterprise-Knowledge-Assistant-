"""
Enterprise Knowledge Assistant — Streamlit Demo Frontend

Connects to the FastAPI backend running at http://localhost:8000.

Start the backend first:
    uv run uvicorn eka.api.main:app --reload

Then start this app in a separate terminal:
    uv run streamlit run app.py
"""

import time

import httpx
import streamlit as st

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

BACKEND_URL = "http://localhost:8000"


# ── Helpers ────────────────────────────────────────────────────────────────────


def check_backend() -> bool:
    """Return True if the FastAPI backend is reachable."""
    try:
        r = httpx.get(f"{BACKEND_URL}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def call_ingest() -> dict:
    """Trigger POST /ingest and return the JSON response."""
    r = httpx.post(f"{BACKEND_URL}/ingest", timeout=300)
    r.raise_for_status()
    return r.json()


def call_query(question: str) -> dict:
    """Call POST /query and return the JSON response."""
    r = httpx.post(
        f"{BACKEND_URL}/query",
        json={"question": question},
        timeout=180,
    )
    r.raise_for_status()
    return r.json()


def score_colour(score: float) -> str:
    """Return a colour hex string based on relevance score."""
    if score >= 0.80:
        return "#2ecc71"  # green
    elif score >= 0.60:
        return "#f39c12"  # amber
    else:
        return "#e74c3c"  # red


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Controls")
    st.divider()

    # Backend status
    st.subheader("Backend Status")
    backend_ok = check_backend()
    if backend_ok:
        st.success("✅ API is running")
    else:
        st.error("❌ API is offline")
        st.info("Start the backend first:\n\n" "```\nuv run uvicorn eka.api.main:app --reload\n```")

    st.divider()

    # Ingest section
    st.subheader("📥 Knowledge Base")
    st.caption(
        "Ingest loads all PDF and Markdown files from `data/raw/`, "
        "chunks them, embeds them, and stores them in LanceDB. "
        "Run this once before asking questions."
    )

    if st.button("▶ Run Ingest", disabled=not backend_ok, use_container_width=True):
        with st.spinner("Ingesting documents — this may take 30–60s on first run..."):
            try:
                result = call_ingest()
                st.success(
                    f"✅ Done! {result['documents_processed']} document(s), "
                    f"{result['chunks_created']} chunks stored."
                )
                st.session_state["ingested"] = True
            except Exception as exc:
                st.error(f"Ingest failed: {exc}")

    st.divider()

    # Settings info
    st.subheader("ℹ️ Config")
    st.caption("Edit `.env` to change these defaults.")
    st.code(
        "EMBEDDING_MODEL = all-MiniLM-L6-v2\n"
        "LLM_MODEL       = llama3.2:3b\n"
        "RETRIEVAL_TOP_K = 4\n"
        "CHUNK_SIZE      = 512",
        language=None,
    )

    st.divider()
    st.caption("Enterprise Knowledge Assistant · M4–M5 RAG Pipeline")


# ── Main area ──────────────────────────────────────────────────────────────────

st.title("📚 Enterprise Knowledge Assistant")
st.caption(
    "Ask natural-language questions about your internal documents. "
    "Every answer is grounded in retrieved source chunks — no hallucination of private data."
)

st.divider()

# ── Suggested questions ────────────────────────────────────────────────────────

SUGGESTED = [
    "What is the return policy for enterprise license holders?",
    "How many days of annual leave are full-time employees entitled to?",
    "What is the minimum password length required?",
    "What is the maximum file size for document ingestion?",
    "How quickly must a security incident be reported?",
    "How long does a password reset link remain valid?",
]

st.subheader("💬 Ask a Question")

# Show suggestion chips
st.caption("Quick start — click a suggestion or type your own:")
cols = st.columns(3)
for i, suggestion in enumerate(SUGGESTED):
    if cols[i % 3].button(
        suggestion[:55] + ("…" if len(suggestion) > 55 else ""),
        key=f"sugg_{i}",
        use_container_width=True,
    ):
        st.session_state["prefill"] = suggestion

# Question input
prefill = st.session_state.pop("prefill", "")
question = st.text_input(
    label="Your question",
    value=prefill,
    placeholder="e.g. What is the enterprise refund policy?",
    label_visibility="collapsed",
)

ask_clicked = st.button(
    "🔍 Ask",
    disabled=not backend_ok or not question.strip(),
    type="primary",
    use_container_width=False,
)

# ── Answer display ─────────────────────────────────────────────────────────────

if ask_clicked and question.strip():
    with st.spinner("Retrieving relevant chunks and generating answer..."):
        t0 = time.time()
        try:
            data = call_query(question.strip())
            elapsed = time.time() - t0
        except httpx.HTTPStatusError as exc:
            st.error(f"API error {exc.response.status_code}: {exc.response.text}")
            st.stop()
        except httpx.ConnectError:
            st.error(
                "Cannot reach the backend. "
                "Make sure `uv run uvicorn eka.api.main:app --reload` is running."
            )
            st.stop()

    st.divider()

    # Answer card
    answer = data.get("answer", "")
    sources = data.get("sources", [])

    col_answer, col_meta = st.columns([3, 1])

    with col_answer:
        st.subheader("🤖 Answer")
        if "No relevant documents" in answer or "Coming in M4" in answer:
            st.warning(answer)
        else:
            st.markdown(
                f"""
                <div style="
                    background:#f8f9fa;
                    border-left:4px solid #4A90D9;
                    padding:16px 20px;
                    border-radius:4px;
                    font-size:1.05rem;
                    line-height:1.6;
                ">
                {answer}
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_meta:
        st.subheader("📊 Metrics")
        st.metric("Response time", f"{elapsed:.1f}s")
        st.metric("Sources retrieved", len(sources))
        if sources:
            top_score = sources[0]["relevance_score"]
            st.metric("Top relevance", f"{top_score:.1%}")

    # Sources
    if sources:
        st.divider()
        st.subheader("📎 Source Citations")
        st.caption(
            "The answer was generated using these document chunks. "
            "Click to expand and read the source text."
        )

        for i, src in enumerate(sources, start=1):
            score = src["relevance_score"]
            colour = score_colour(score)
            filename = src["filename"]
            page = src.get("page", 0)
            chunk_idx = src.get("chunk_index", 0)
            content = src.get("content", "")

            header = (
                f"[{i}] **{filename}** · Page {page} · Chunk {chunk_idx} · "
                f"<span style='color:{colour};font-weight:bold'>{score:.1%} relevance</span>"
            )

            with st.expander(f"[{i}] {filename}  —  {score:.1%} relevance", expanded=(i == 1)):
                st.markdown(header, unsafe_allow_html=True)
                st.divider()
                st.markdown(
                    f"""
                    <div style="
                        background:#ffffff;
                        border:1px solid #dee2e6;
                        padding:12px 16px;
                        border-radius:4px;
                        font-size:0.9rem;
                        line-height:1.5;
                        white-space:pre-wrap;
                    ">
                    {content}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    else:
        st.info(
            "No source chunks were retrieved. "
            "Make sure you have run Ingest in the sidebar first."
        )

# ── Empty state ────────────────────────────────────────────────────────────────

elif not ask_clicked:
    st.markdown(
        """
        <div style="
            text-align:center;
            padding:60px 20px;
            color:#6c757d;
        ">
            <div style="font-size:3rem">📄</div>
            <div style="font-size:1.1rem;margin-top:12px;">
                Type a question above or click a suggestion to get started.
            </div>
            <div style="font-size:0.9rem;margin-top:8px;">
                If this is your first time, click <strong>▶ Run Ingest</strong>
                in the sidebar to load the documents first.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
