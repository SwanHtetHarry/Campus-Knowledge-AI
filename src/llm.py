"""Talk to the language model. Both providers expose one method: stream()."""

from collections.abc import Iterator

from src import config


class LLMError(RuntimeError):
    """A generation failure with a message that is safe to show to users."""


class OllamaLLM:
    """Local model: free and private, but slower and weaker than a large API model."""

    name = f"{config.OLLAMA_MODEL} (local, Ollama)"

    def stream(self, system: str, messages: list[dict], max_tokens: int = 350) -> Iterator[str]:
        import httpx
        import ollama

        try:
            for part in ollama.chat(
                model=config.OLLAMA_MODEL,
                messages=[{"role": "system", "content": system}, *messages],
                stream=True,
                keep_alive="30m",
                # temperature 0 keeps answers close to the sources and repeatable.
                options={"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": max_tokens},
            ):
                yield part["message"]["content"]
        except ollama.ResponseError as error:
            if error.status_code == 404:
                raise LLMError(f"Model not found. Run: ollama pull {config.OLLAMA_MODEL}") from error
            raise LLMError("Ollama could not generate an answer.") from error
        except (ConnectionError, httpx.HTTPError) as error:
            raise LLMError("Ollama is not running. Start the Ollama app and try again.") from error


class ClaudeLLM:
    """Claude API: stronger answers, paid per use, credentials read from the environment."""

    name = f"{config.CLAUDE_MODEL} (Claude API)"

    def stream(self, system: str, messages: list[dict], max_tokens: int = 16000) -> Iterator[str]:
        import anthropic

        try:
            client = anthropic.Anthropic()
            # If a safety classifier declines the request, the API retries it
            # on a fallback model inside the same call.
            with client.beta.messages.stream(
                model=config.CLAUDE_MODEL,
                max_tokens=max_tokens,
                system=system,
                messages=messages,
                output_config={"effort": "low"},  # short factual answers
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            ) as stream:
                yield from stream.text_stream
                if stream.get_final_message().stop_reason == "refusal":
                    raise LLMError("The model declined to answer this question.")
        except anthropic.AuthenticationError as error:
            raise LLMError("The Claude API credentials are missing or invalid.") from error
        except anthropic.RateLimitError as error:
            raise LLMError("The Claude API is busy. Please try again shortly.") from error
        except anthropic.APIStatusError as error:
            raise LLMError(f"The Claude API returned an error ({error.status_code}).") from error
        except anthropic.APIConnectionError as error:
            raise LLMError("Could not reach the Claude API. Check your connection.") from error
        except (anthropic.AnthropicError, TypeError) as error:
            # Raised before sending when no credentials are configured.
            raise LLMError("The Claude API is not configured. See the README.") from error


def get_llm(provider: str = config.LLM_PROVIDER):
    if provider == "ollama":
        return OllamaLLM()
    if provider == "claude":
        return ClaudeLLM()
    if provider == "none":
        return None
    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")
