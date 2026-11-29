from ..config import settings
from ..core.registry import register
from .base import BaseLLM


@register("llm", "ollama")
class OllamaChatModel(BaseLLM):
    """Chat model served by a local Ollama server.

    The prompt string is sent as one user message, optionally preceded by a
    system message, and only the answer text is returned.

    Args:
        model_name: Ollama model tag (must be pulled first); defaults to settings.llm_model.
        base_url: Ollama server URL; defaults to settings.ollama_url.
        temperature: 0 = deterministic, higher = more creative.
        num_ctx: Context window in tokens; prompts longer than this are cut silently.
        num_predict: Max tokens to generate (reasoning + answer); None = server default.
        reasoning: None = don't send the option (instruct models).
            True or "low" / "medium" / "high" = thinking models (e.g. gpt-oss);
            the thinking is kept out of the answer.
        timeout: Seconds to wait for one call.
        system_prompt: Optional standing instructions sent before every prompt.
    Raises:
        ResponseError: If the model is not pulled (checked at creation).
        ConnectionError: If the Ollama server is not reachable.
    """

    provider = "ollama"

    def __init__(
        self,
        model_name: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        num_ctx: int = 8192,
        num_predict: int | None = None,
        reasoning: bool | str | None = None,
        timeout: float | None = None,
        system_prompt: str | None = None,
    ):
        from langchain_ollama import ChatOllama

        self.model_name = model_name or settings.llm_model
        self.system_prompt = system_prompt
        self.chat = ChatOllama(
            model=self.model_name,
            base_url=base_url or settings.ollama_url,
            temperature=temperature,
            num_ctx=num_ctx,
            num_predict=num_predict,
            reasoning=reasoning,
            client_kwargs={"timeout": timeout} if timeout else {},
            validate_model_on_init=True,
        )

    def _messages(self, prompt: str, system: str | None = None):
        """Wrap a prompt string as [system?, user] chat messages."""
        from langchain_core.messages import HumanMessage, SystemMessage

        messages = []
        if system or self.system_prompt:
            messages.append(SystemMessage(content=system or self.system_prompt))
        messages.append(HumanMessage(content=prompt))
        return messages

    def generate(self, prompt, system=None):
        """Ask the model and wait for the complete answer."""
        return self.chat.invoke(self._messages(prompt, system)).content

    def stream(self, prompt):
        """Yield answer pieces as they are written; empty pieces are skipped."""
        for chunk in self.chat.stream(self._messages(prompt)):
            if chunk.content:
                yield chunk.content
