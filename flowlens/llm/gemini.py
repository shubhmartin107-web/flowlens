from __future__ import annotations

from typing import Optional

import httpx

from flowlens.llm.base import LLMProvider


class GeminiProvider(LLMProvider):
    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-2.0-flash",
    ) -> None:
        self.api_key = api_key or ""
        self.model = model
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=60.0)
        return self._client

    async def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> str:
        if not self.api_key:
            return ""

        client = await self._get_client()
        contents = []
        if system_prompt:
            contents.append({"role": "user", "parts": [{"text": system_prompt + "\n\n" + prompt}]})
        else:
            contents.append({"role": "user", "parts": [{"text": prompt}]})

        response = await client.post(
            f"{self.BASE_URL}/{self.model}:generateContent",
            params={"key": self.api_key},
            json={
                "contents": [
                    {"role": "user", "parts": [{"text": system_prompt + "\n\n" + prompt}]}
                    if system_prompt
                    else {"role": "user", "parts": [{"text": prompt}]}
                ],
                "generationConfig": {
                    "temperature": temperature,
                    "maxOutputTokens": max_tokens,
                },
            },
        )
        response.raise_for_status()
        data = response.json()
        candidates = data.get("candidates", [])
        if candidates:
            return candidates[0].get("content", {}).get("parts", [{}])[0].get("text", "")
        return ""

    async def is_available(self) -> bool:
        return bool(self.api_key)
