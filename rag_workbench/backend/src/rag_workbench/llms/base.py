from abc import ABC, abstractmethod
from collections.abc import Iterator


class BaseLLM(ABC):
    """Contract that every text-generation model must follow.

    Subclasses wrap one LLM provider and are registered with
    @register("llm", "<name>").
    """

    name: str = "base"
    provider: str | None = None

    @abstractmethod
    def generate(self, prompt: str, system: str | None = None) -> str:
        """Generate a full answer.

        Args:
            prompt: Complete prompt text.
            system: Optional instructions for this call (overrides the default system prompt).
        Returns:
            The model's answer text.
        """
        ...

    @abstractmethod
    def stream(self, prompt: str) -> Iterator[str]:
        """Generate an answer piece by piece (for live output).

        Args:
            prompt: Complete prompt text.
        Returns:
            Iterator of text pieces; joined, they equal generate()'s answer.
        """
        ...
