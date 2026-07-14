"""
AnswerGenerator: orchestrates prompt construction + LLM call.

This is intentionally thin — it calls build_prompt() then llm.generate(),
wraps the result in AnswerResult, and returns. No logic beyond wiring.

Keeping it thin means:
  - build_prompt() is independently testable (pure function)
  - LLMProvider is independently testable (mockable ABC)
  - AnswerGenerator tests only need to verify the wiring

Interview talking point:
    "The generator is a coordinator, not a logic owner. If the answer
    quality is bad, the problem is in the prompt template. If the call
    fails, the problem is in the LLM provider. The generator itself
    has almost nothing that can go wrong — and that's intentional."
"""

import logging
from dataclasses import dataclass

from eka.generation.base import LLMProvider
from eka.generation.prompt import build_prompt
from eka.retrieval.models import RetrievedChunk

logger = logging.getLogger(__name__)


@dataclass
class AnswerResult:
    """
    The output of the generation step.

    Attributes:
        answer:  LLM-generated answer text grounded in the retrieved context.
        sources: The retrieved chunks that were injected into the prompt.
                 The route handler converts these to SourceReference objects
                 for the API response.
    """

    answer: str
    sources: list[RetrievedChunk]


class AnswerGenerator:
    """
    Generates a grounded answer for a question given retrieved context chunks.

    Args:
        llm: Any LLMProvider implementation (Ollama, Bedrock, …).
    """

    def __init__(self, llm: LLMProvider) -> None:
        self._llm = llm

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> AnswerResult:
        """
        Build a RAG prompt from the question and chunks, call the LLM,
        and return the answer with source attribution.

        Args:
            question: The user's natural-language question.
            chunks:   Retrieved chunks sorted by relevance (from M3 Retriever).
                      May be empty — prompt handles this gracefully.

        Returns:
            AnswerResult with the LLM answer and the source chunks.

        Raises:
            LLMError: Propagated from the LLMProvider if the call fails.
                      The route handler converts this to HTTP 500.
        """
        logger.info(
            "Generating answer for: %r using %d chunks",
            question,
            len(chunks),
        )

        # Step 1 — build the prompt
        prompt = build_prompt(question=question, chunks=chunks)

        # Step 2 — call the LLM (may raise LLMError)
        answer = self._llm.generate(prompt)

        logger.info(
            "Answer generated: %d chars from %d source chunks",
            len(answer),
            len(chunks),
        )

        # Step 3 — return result with the same chunks as sources
        # (the route handler formats them into SourceReference objects)
        return AnswerResult(answer=answer, sources=chunks)
