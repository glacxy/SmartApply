import math
import os
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit

import httpx
from dotenv import load_dotenv


DEFAULT_LLM_PROVIDER = "openai_compatible"
OPENAI_PROVIDER_ALIASES = {"openai", "openai_compatible"}
DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_LLM_BASE_URL = "https://api.openai.com/v1"
DEFAULT_LLM_TEMPERATURE = 0.2
DEFAULT_LLM_MAX_TOKENS = 500
DEFAULT_LLM_TIMEOUT_SECONDS = 30.0

load_dotenv()


class LLMError(RuntimeError):
    pass


class LLMConfigurationError(LLMError):
    pass


class LLMProviderError(LLMError):
    pass


@dataclass(frozen=True)
class LLMConfiguration:
    provider: str
    model: str
    api_key: str
    base_url: str
    temperature: float
    max_tokens: int
    timeout_seconds: float


def _environment_float(name: str, default: float) -> float:
    raw_value = os.getenv(name, str(default)).strip()
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise LLMConfigurationError(
            "{} must be a number.".format(name)
        ) from exc
    if not math.isfinite(value):
        raise LLMConfigurationError(
            "{} must be a finite number.".format(name)
        )
    return value


def get_llm_configuration() -> LLMConfiguration:
    provider = os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER).strip().lower()
    if provider not in OPENAI_PROVIDER_ALIASES:
        raise LLMConfigurationError(
            "Unsupported LLM_PROVIDER. Currently supported: openai."
        )
    provider = DEFAULT_LLM_PROVIDER

    model = os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL).strip()
    if not model:
        raise LLMConfigurationError("LLM_MODEL must not be empty.")
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        raise LLMConfigurationError(
            "LLM is not configured. Set LLM_API_KEY before requesting an answer."
        )

    base_url = os.getenv("LLM_BASE_URL", DEFAULT_LLM_BASE_URL).strip()
    parsed_url = urlsplit(base_url)
    if (
        parsed_url.scheme not in ("http", "https")
        or not parsed_url.netloc
        or parsed_url.username is not None
        or parsed_url.password is not None
        or parsed_url.query
        or parsed_url.fragment
    ):
        raise LLMConfigurationError(
            "LLM_BASE_URL must be an HTTP(S) base URL without credentials or query parameters."
        )

    temperature = _environment_float(
        "LLM_TEMPERATURE",
        DEFAULT_LLM_TEMPERATURE,
    )
    if not 0 <= temperature <= 2:
        raise LLMConfigurationError("LLM_TEMPERATURE must be between 0 and 2.")

    max_tokens_value = os.getenv(
        "LLM_MAX_TOKENS",
        str(DEFAULT_LLM_MAX_TOKENS),
    ).strip()
    try:
        max_tokens = int(max_tokens_value)
    except ValueError as exc:
        raise LLMConfigurationError("LLM_MAX_TOKENS must be an integer.") from exc
    if not 1 <= max_tokens <= 8192:
        raise LLMConfigurationError(
            "LLM_MAX_TOKENS must be between 1 and 8192."
        )

    timeout_seconds = _environment_float(
        "LLM_TIMEOUT_SECONDS",
        DEFAULT_LLM_TIMEOUT_SECONDS,
    )
    if not 1 <= timeout_seconds <= 120:
        raise LLMConfigurationError(
            "LLM_TIMEOUT_SECONDS must be between 1 and 120."
        )

    return LLMConfiguration(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url.rstrip("/"),
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
    )


class ChatCompletionProvider(Protocol):
    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        ...


class OpenAICompatibleProvider:
    def __init__(
        self,
        configuration: LLMConfiguration,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.configuration = configuration
        self.client = client

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> str:
        payload = {
            "model": self.configuration.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {
            "Authorization": "Bearer {}".format(self.configuration.api_key),
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        if self.client is not None:
            response = await self._post(self.client, payload, headers)
        else:
            async with httpx.AsyncClient(
                timeout=self.configuration.timeout_seconds
            ) as client:
                response = await self._post(client, payload, headers)

        if response.status_code < 200 or response.status_code >= 300:
            raise LLMProviderError(
                "LLM provider returned HTTP {}.".format(response.status_code)
            )
        try:
            result = response.json()
        except ValueError as exc:
            raise LLMProviderError(
                "LLM provider returned an invalid response."
            ) from exc
        try:
            answer = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMProviderError(
                "LLM provider response did not contain a chat completion."
            ) from exc
        if not isinstance(answer, str) or not answer.strip():
            raise LLMProviderError("LLM provider returned an empty answer.")
        return answer.strip()

    async def _post(
        self,
        client: httpx.AsyncClient,
        payload: dict[str, object],
        headers: dict[str, str],
    ) -> httpx.Response:
        try:
            return await client.post(
                "{}/chat/completions".format(self.configuration.base_url),
                json=payload,
                headers=headers,
            )
        except httpx.TimeoutException:
            raise LLMProviderError("LLM provider request timed out.") from None
        except httpx.RequestError:
            raise LLMProviderError(
                "Could not connect to the configured LLM provider."
            ) from None
