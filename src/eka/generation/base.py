"""
Abstract LLMProvider interface.

Every LLM implementation (Ollama, AWS Bedrock, OpenAI, etc.) must subclass
this and implement generate(). The AnswerGenerator depends on this interface,
not on any concrete provider — swapping Ollama for Bedrock in M6 requires
adding one new class, nothing else changes.

Interview talking point:
    "Same pattern as EmbeddingProvider — abstract base class enforces the
    contract at definition time. If someone adds a new provider and forgets
    to implement generate(), Python raises TypeError on instantiation, not
    at 2am when the first query hits production."
"""

from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Abstract base class for all LLM providers."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """
        Generate a text response for the given prompt.

        Args:
            prompt: The fully-constructed prompt string (including context
                    and the user's question). Built by prompt.build_prompt().

        Returns:
            The LLM's response as a plain string. May be empty if the model
            produces no output (callers should handle this gracefully).

        Raises:
            LLMError: If the provider is unreachable or returns an error.
                      Defined in each concrete implementation module.
        """
        ...
