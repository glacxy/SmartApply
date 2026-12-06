from collections.abc import Callable

from app.services.llm_provider import (
    ChatCompletionProvider,
    LLMConfiguration,
    LLMProviderError,
    OpenAICompatibleProvider,
    get_llm_configuration,
)


ProviderFactory = Callable[[LLMConfiguration], ChatCompletionProvider]
ConfigurationLoader = Callable[[], LLMConfiguration]


class LLMService:
    def __init__(
        self,
        provider_factory: ProviderFactory = OpenAICompatibleProvider,
        configuration_loader: ConfigurationLoader = get_llm_configuration,
    ) -> None:
        self.provider_factory = provider_factory
        self.configuration_loader = configuration_loader

    async def generate_answer(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> dict[str, str]:
        configuration = self.configuration_loader()
        provider = self.provider_factory(configuration)
        answer = await provider.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=configuration.temperature,
            max_tokens=configuration.max_tokens,
        )
        if not isinstance(answer, str) or not answer.strip():
            raise LLMProviderError("LLM provider returned an empty answer.")
        return {
            "answer": answer.strip(),
            "provider": configuration.provider,
            "model": configuration.model,
        }
