from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional


class LLMProvider(ABC):
    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> str: ...

    @abstractmethod
    async def is_available(self) -> bool: ...


class ProviderChain:
    def __init__(self, providers: list[LLMProvider]) -> None:
        self.providers = providers

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> str:
        errors: list[str] = []
        for provider in self.providers:
            try:
                if await provider.is_available():
                    return await provider.generate(prompt, system_prompt, temperature, max_tokens)
            except Exception as e:
                errors.append(f"{type(provider).__name__}: {e}")
        return ""

    @classmethod
    def from_config(
        cls,
        primary: str = "none",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> ProviderChain:
        providers: list[LLMProvider] = []

        if primary == "deepseek" or primary == "auto":
            from flowlens.llm.deepseek import DeepSeekProvider
            providers.append(DeepSeekProvider(api_key=api_key, model=model))

        if primary == "gemini" or primary == "auto":
            from flowlens.llm.gemini import GeminiProvider
            providers.append(GeminiProvider(api_key=api_key, model=model))

        if primary == "groq" or primary == "auto":
            from flowlens.llm.groq import GroqProvider
            providers.append(GroqProvider(api_key=api_key, model=model))

        return cls(providers)
