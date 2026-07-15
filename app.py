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

# ── Global CSS — force dark text inside light-background custom divs ───────────
# Streamlit's dark mode makes all text white by default. Any inline HTML div
# with a light background needs an explicit color override to stay readable.
st.markdown(
    """
    <style>
    .eka-answer {
        background: #f0f4ff;
        border-left: 4px solid #4A90D9;
        padding: 16px 20px;
        border-radius: 4px;
        font-size: 1.05rem;
        line-height: 1.7;
        color: #1a1a1a !important;
    }
    .eka-chunk {
        background: #fafafa;
        border: 1px solid #dee2e6;
        padding: 12px 16px;
        border-radius: 4px;
        font-size: 0.9rem;
        line-height: 1.5;
        white-space: pre-wrap;
        color: #1a1a1a !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session state initialisation ───────────────────────────────────────────────
# Initialise all keys upfront so they always exist regardless of rerun order.
if "question" not in st.session_state:
    st.session_state["question"] = ""
if "trigger_query" not in st.session_state:
    st.session_state["trigger_query"] = False
if "last_result" not in st.session_state:
    st.session_state["last_result"] = None
if "last_elapsed" not in st.session_state:
    st.session_state["last_elapsed"] = 0.0


# ── Helpers ────────────────────────────────────────────────────────────────────


def check_backend() -> bool:
    """Return True if the FastAPI backend is reachable."""
    try:
        r = httpx.get(f"{BACKEND_URL}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def call_ingest() -> dict:
    r = httpx.post(f"{BACKEND_URL}/ingest", timeout=300)
    r.raise_for_status()
    return r.json()


def call_query(question: str) -> dict:
    r = httpx.post(
        f"{BACKEND_URL}/query",
        json={"question": question},
        timeout=180,
    )
    r.raise_for_status()
    return r.json()


def score_colour(score: float) -> str:
    if score >= 0.80:
        return "#2ecc71"  # green
    elif score >= 0.60:
        return "#f39c12"  # amber
    else:
        return "#e74c3c"  # red


def set_question_and_query(q: str) -> None:
    """Set the question in session state and flag an immediate query run."""
    st.session_state["question"] = q
    st.session_state["trigger_query"] = True
    # Clear previous result so the UI resets cleanly
    st.session_state["last_result"] = None


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Controls")
    st.divider()

    st.subheader("Backend Status")
    backend_ok = check_backend()
    if backend_ok:
        st.success("✅ API is running")
    else:
        st.error("❌ API is offline")
        st.info("Start the backend:\n\n```\nuv run uvicorn eka.api.main:app --reload\n```")

    st.divider()

    st.subheader("📥 Knowledge Base")
    st.caption(
        "Ingest loads all files from `data/raw/`, chunks, embeds, "
        "and stores them in LanceDB. Run once before asking questions."
    )

    if st.button("▶ Run Ingest", disabled=not backend_ok, use_container_width=True):
        with st.spinner("Ingesting documents — may take 30–90s on first run..."):
            try:
                result = call_ingest()
                st.success(
                    f"✅ Done!  {result['documents_processed']} doc(s), "
                    f"{result['chunks_created']} chunks stored."
                )
            except Exception as exc:
                st.error(f"Ingest failed: {exc}")

    st.divider()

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
    st.caption("Enterprise Knowledge Assistant · RAG Pipeline")


# ── Main area ──────────────────────────────────────────────────────────────────

st.title("📚 Enterprise Knowledge Assistant")
st.caption(
    "Ask natural-language questions about your internal documents. "
    "Every answer is grounded in retrieved source chunks — no hallucination."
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
st.caption("Click a suggestion to ask immediately, or type your own question below:")

cols = st.columns(3)
for i, suggestion in enumerate(SUGGESTED):
    label = suggestion[:55] + ("…" if len(suggestion) > 55 else "")
    if cols[i % 3].button(label, key=f"sugg_{i}", use_container_width=True):
        # Clicking a chip sets the question AND immediately triggers the query.
        set_question_and_query(suggestion)
        st.rerun()

# ── Question text input ────────────────────────────────────────────────────────
# `key="question"` binds the widget directly to session state —
# its value persists across reruns without manual pop/push.

st.text_input(
    label="Your question",
    key="question",
    placeholder="e.g. What is the enterprise refund policy?",
    label_visibility="collapsed",
)

ask_clicked = st.button(
    "🔍 Ask",
    disabled=not backend_ok or not st.session_state["question"].strip(),
    type="primary",
)

if ask_clicked:
    st.session_state["trigger_query"] = True
    st.session_state["last_result"] = None

# ── Execute query if triggered ─────────────────────────────────────────────────
# This block runs both when the Ask button is clicked AND when a chip is clicked,
# because both paths set trigger_query=True and call st.rerun().

if st.session_state["trigger_query"] and st.session_state["question"].strip():
    st.session_state["trigger_query"] = False  # reset flag immediately

    with st.spinner("Retrieving relevant chunks and generating answer..."):
        t0 = time.time()
        try:
            data = call_query(st.session_state["question"].strip())
            st.session_state["last_result"] = data
            st.session_state["last_elapsed"] = round(time.time() - t0, 1)
        except httpx.HTTPStatusError as exc:
            st.error(f"API error {exc.response.status_code}: {exc.response.text}")
            st.stop()
        except httpx.ConnectError:
            st.error(
                "Cannot reach the backend. "
                "Is `uv run uvicorn eka.api.main:app --reload` running?"
            )
            st.stop()
        except Exception as exc:
            st.error(f"Unexpected error: {exc}")
            st.stop()

# ── Display result ─────────────────────────────────────────────────────────────
# Stored in session state so it survives across reruns (e.g. sidebar interactions).

if st.session_state["last_result"] is not None:
    data = st.session_state["last_result"]
    elapsed = st.session_state["last_elapsed"]

    answer = data.get("answer", "")
    sources = data.get("sources", [])

    st.divider()

    col_answer, col_meta = st.columns([3, 1])

    with col_answer:
        st.subheader("🤖 Answer")
        if "No relevant documents" in answer:
            st.warning(answer)
        else:
            st.markdown(
                f'<div class="eka-answer">{answer}</div>',
                unsafe_allow_html=True,
            )

    with col_meta:
        st.subheader("📊 Metrics")
        st.metric("Response time", f"{elapsed}s")
        st.metric("Sources retrieved", len(sources))
        if sources:
            st.metric("Top relevance", f"{sources[0]['relevance_score']:.1%}")

    if sources:
        st.divider()
        st.subheader("📎 Source Citations")
        st.caption("Click a source to expand and read the exact chunk the answer was drawn from.")

        for i, src in enumerate(sources, start=1):
            score = src["relevance_score"]
            colour = score_colour(score)
            filename = src["filename"]
            page = src.get("page", 0)
            chunk_idx = src.get("chunk_index", 0)
            content = src.get("content", "")

            with st.expander(f"[{i}]  {filename}  —  {score:.1%} relevance", expanded=(i == 1)):
                st.markdown(
                    f"**{filename}** · Page {page} · Chunk {chunk_idx} · "
                    f"<span style='color:{colour};font-weight:bold'>{score:.1%} relevance</span>",
                    unsafe_allow_html=True,
                )
                st.divider()
                st.markdown(
                    f'<div class="eka-chunk">{content}</div>',
                    unsafe_allow_html=True,
                )
    else:
        st.info(
            "No source chunks were retrieved. "
            "Run **▶ Run Ingest** in the sidebar first, then try again."
        )

# ── Empty state (nothing asked yet) ───────────────────────────────────────────

elif not st.session_state["question"]:
    st.markdown(
        """
        <div style="text-align:center;padding:60px 20px;color:#6c757d;">
            <div style="font-size:3rem">📄</div>
            <div style="font-size:1.1rem;margin-top:12px;">
                Click a suggestion above or type your own question to get started.
            </div>
            <div style="font-size:0.9rem;margin-top:8px;">
                First time? Click <strong>▶ Run Ingest</strong> in the sidebar
                to load the documents.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
