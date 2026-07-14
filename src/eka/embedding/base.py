"""
Abstract EmbeddingProvider interface.

Every embedding implementation (HuggingFace, AWS Bedrock, OpenAI, etc.)
must subclass this and implement embed() and dimension.

Why an abstract base class?
    The pipeline, retriever, and any future components depend on this
    interface, not on a concrete implementation. Swapping from HuggingFace
    to Bedrock in M6 requires adding one new class — nothing else changes.
    This is the open/closed principle: open for extension, closed for
    modification.

Interview talking point:
    "I used ABC to enforce the interface at class definition time, not
    at runtime. If someone forgets to implement embed(), Python raises
    TypeError immediately on instantiation — you can't accidentally
    ship an incomplete provider."
"""

from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """
    Abstract base class for all embedding providers.

    Implementations must be stateless with respect to individual texts —
    the same text always produces the same vector for a given model.
    """

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Convert a list of texts into a list of float vectors.

        Args:
            texts: List of strings to embed. May be empty.

        Returns:
            List of float vectors, one per input text.
            Returns [] for empty input.
            All vectors must have the same length (== self.dimension).
        """
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        """The length of each embedding vector produced by this provider."""
        ...
