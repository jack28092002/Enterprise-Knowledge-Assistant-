"""
Prompt builder for RAG answer generation.

build_prompt() is a pure function: same inputs always produce the same output,
no side effects, no external dependencies. This makes it trivially testable
and easy to iterate on without touching any other component.

Prompt design principles:
  1. Grounding instruction first — tell the LLM what it must do before
     showing it the context. This reduces the chance it ignores the context.
  2. Numbered citation blocks — [1], [2], … so the LLM can reference sources
     in its answer and we can parse those references back.
  3. Source metadata in each block — filename and page so the answer can
     cite the exact document location.
  4. Explicit "if not in context" instruction — reduces hallucination by
     giving the LLM a safe fallback instead of forcing it to guess.
  5. Blank "Answer:" line at the end — most instruction-tuned models
     complete the nearest open-ended prompt naturally.

Interview talking point:
    "The prompt template is the most important piece of a RAG system.
    Getting the format wrong is the number-one cause of the LLM ignoring
    the injected context. I keep it as a pure function so any change is
    immediately visible in the unit tests — regressions surface in CI,
    not in a demo."
"""

from eka.retrieval.models import RetrievedChunk


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """
    Build a RAG prompt that injects retrieved chunks as numbered context blocks.

    Args:
        question: The user's natural-language question.
        chunks:   Retrieved chunks, sorted by relevance (highest first).
                  Each chunk becomes one numbered context block.

    Returns:
        A fully-formed prompt string ready to be passed to any LLM.
    """
    lines: list[str] = []

    # ── Grounding instruction ──────────────────────────────────────────────────
    lines.append(
        "You are a helpful assistant for an enterprise knowledge base. "
        "Answer the question using ONLY the context provided below. "
        "If the answer is not found in the context, say: "
        "'I could not find an answer in the provided documents.' "
        "Do not use prior knowledge or make up information. "
        "When you use information from a context block, cite it using its "
        "number in square brackets, e.g. [1] or [2]."
    )
    lines.append("")

    # ── Context blocks ─────────────────────────────────────────────────────────
    if chunks:
        lines.append("Context:")
        lines.append("")
        for i, chunk in enumerate(chunks, start=1):
            lines.append(
                f"[{i}] Source: {chunk.source} | Page: {chunk.page} "
                f"| Relevance: {chunk.score:.2f}"
            )
            lines.append("---")
            lines.append(chunk.content.strip())
            lines.append("---")
            lines.append("")
    else:
        lines.append("Context: (no documents available)")
        lines.append("")

    # ── Question ───────────────────────────────────────────────────────────────
    lines.append(f"Question: {question}")
    lines.append("")
    lines.append("Answer:")

    return "\n".join(lines)
