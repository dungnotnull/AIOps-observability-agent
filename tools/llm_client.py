"""
Unified LLM Client — Claude (primary) → OpenAI (fallback) → Ollama (offline).

Supports streaming, retry with exponential backoff, and cost tracking.
"""

import asyncio
import logging
import time
from typing import Any, AsyncIterator

logger = logging.getLogger(__name__)

PROVIDER_PRIORITY = ["claude", "openai", "ollama"]

COST_PER_1K = {
    "claude-opus-4-8":       {"input": 0.015,  "output": 0.075},
    "claude-sonnet-4-6":     {"input": 0.003,  "output": 0.015},
    "gpt-4o":                {"input": 0.005,  "output": 0.015},
    "gpt-4o-mini":           {"input": 0.00015,"output": 0.0006},
    "llama3":                {"input": 0.0,    "output": 0.0},
    "mistral":               {"input": 0.0,    "output": 0.0},
}


class LLMClient:
    """
    Unified client for Claude / OpenAI / Ollama with automatic fallback.

    Usage:
        client = LLMClient(config=cfg)
        response = await client.complete(prompt="...", system="...", max_tokens=500)
    """

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        llm_cfg = self.config.get("llm", {})
        self.primary_provider = llm_cfg.get("primary_provider", "claude")
        self.claude_model = llm_cfg.get("claude_model", "claude-opus-4-8")
        self.openai_model = llm_cfg.get("openai_model", "gpt-4o")
        self.ollama_model = llm_cfg.get("ollama_model", "llama3")
        self.ollama_base_url = llm_cfg.get("ollama_base_url", "http://localhost:11434")
        self.max_retries = llm_cfg.get("max_retries", 3)
        self.retry_base_delay = llm_cfg.get("retry_base_delay", 1.0)
        self._cost_log: list[dict] = []

    async def complete(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 1024,
        temperature: float = 0.3,
        stream: bool = False,
    ) -> str:
        """
        Send a completion request with provider fallback.

        Tries providers in order: primary → fallback chain.
        Returns the first successful response text.
        """
        providers = self._build_provider_chain()
        last_error: Exception | None = None

        for provider in providers:
            try:
                start = time.monotonic()
                response = await self._complete_with_provider(
                    provider=provider,
                    prompt=prompt,
                    system=system,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                elapsed = time.monotonic() - start
                self._log_cost(provider, prompt, response, elapsed)
                return response
            except Exception as exc:
                last_error = exc
                logger.warning("LLM provider %s failed: %s — trying next", provider, exc)
                continue

        raise RuntimeError(f"All LLM providers failed. Last error: {last_error}")

    async def stream(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> AsyncIterator[str]:
        """Stream response tokens from the primary provider."""
        provider = self.primary_provider
        if provider == "claude":
            async for chunk in self._stream_claude(prompt, system, max_tokens, temperature):
                yield chunk
        elif provider == "openai":
            async for chunk in self._stream_openai(prompt, system, max_tokens, temperature):
                yield chunk
        else:
            response = await self.complete(prompt, system, max_tokens, temperature)
            yield response

    # ── Provider implementations ──────────────────────────────────────────────

    async def _complete_with_provider(
        self, provider: str, prompt: str, system: str,
        max_tokens: int, temperature: float,
    ) -> str:
        for attempt in range(self.max_retries):
            try:
                if provider == "claude":
                    return await self._complete_claude(prompt, system, max_tokens, temperature)
                elif provider == "openai":
                    return await self._complete_openai(prompt, system, max_tokens, temperature)
                elif provider == "ollama":
                    return await self._complete_ollama(prompt, system, max_tokens, temperature)
                else:
                    raise ValueError(f"Unknown provider: {provider}")
            except Exception as exc:
                if attempt < self.max_retries - 1:
                    delay = self.retry_base_delay * (2 ** attempt)
                    logger.debug("Retry %d/%d for %s after %.1fs: %s",
                                 attempt + 1, self.max_retries, provider, delay, exc)
                    await asyncio.sleep(delay)
                else:
                    raise

    async def _complete_claude(
        self, prompt: str, system: str, max_tokens: int, temperature: float
    ) -> str:
        import os
        try:
            import anthropic
        except ImportError:
            raise RuntimeError("anthropic package not installed")

        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")

        client = anthropic.AsyncAnthropic(api_key=api_key)
        message = await client.messages.create(
            model=self.claude_model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system or "You are a helpful assistant.",
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text if message.content else ""

    async def _complete_openai(
        self, prompt: str, system: str, max_tokens: int, temperature: float
    ) -> str:
        import os
        try:
            from openai import AsyncOpenAI
        except ImportError:
            raise RuntimeError("openai package not installed")

        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set")

        client = AsyncOpenAI(api_key=api_key)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        resp = await client.chat.completions.create(
            model=self.openai_model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=messages,
        )
        return resp.choices[0].message.content or ""

    async def _complete_ollama(
        self, prompt: str, system: str, max_tokens: int, temperature: float
    ) -> str:
        import json
        try:
            import httpx
            payload = {
                "model": self.ollama_model,
                "prompt": f"{system}\n\n{prompt}" if system else prompt,
                "stream": False,
                "options": {"num_predict": max_tokens, "temperature": temperature},
            }
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(
                    f"{self.ollama_base_url}/api/generate", json=payload
                )
                resp.raise_for_status()
                return resp.json().get("response", "")
        except ImportError:
            import urllib.request
            payload = json.dumps({
                "model": self.ollama_model,
                "prompt": f"{system}\n\n{prompt}" if system else prompt,
                "stream": False,
            }).encode()
            req = urllib.request.Request(
                f"{self.ollama_base_url}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read()).get("response", "")

    async def _stream_claude(
        self, prompt: str, system: str, max_tokens: int, temperature: float
    ) -> AsyncIterator[str]:
        import os
        try:
            import anthropic
        except ImportError:
            yield await self._complete_claude(prompt, system, max_tokens, temperature)
            return

        api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        client = anthropic.AsyncAnthropic(api_key=api_key)
        async with client.messages.stream(
            model=self.claude_model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system or "You are a helpful assistant.",
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            async for text in stream.text_stream:
                yield text

    async def _stream_openai(
        self, prompt: str, system: str, max_tokens: int, temperature: float
    ) -> AsyncIterator[str]:
        import os
        try:
            from openai import AsyncOpenAI
        except ImportError:
            yield await self._complete_openai(prompt, system, max_tokens, temperature)
            return

        client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY", ""))
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        async with client.beta.chat.completions.stream(
            model=self.openai_model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=messages,
        ) as stream:
            async for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    yield delta

    # ── Cost tracking ─────────────────────────────────────────────────────────

    def _log_cost(self, provider: str, prompt: str, response: str, elapsed: float):
        model = {"claude": self.claude_model, "openai": self.openai_model, "ollama": self.ollama_model}.get(provider, "unknown")
        rates = COST_PER_1K.get(model, {"input": 0, "output": 0})
        input_tokens = len(prompt) // 4  # rough estimate
        output_tokens = len(response) // 4
        cost_usd = (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1000

        entry = {
            "provider": provider,
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": cost_usd,
            "elapsed_seconds": round(elapsed, 2),
        }
        self._cost_log.append(entry)

        if cost_usd > 0.01:
            logger.debug("LLM cost: $%.4f (%s, %d+%d tokens, %.1fs)",
                         cost_usd, model, input_tokens, output_tokens, elapsed)

    def get_cost_summary(self) -> dict[str, Any]:
        by_provider: dict[str, dict] = {}
        for entry in self._cost_log:
            p = entry["provider"]
            if p not in by_provider:
                by_provider[p] = {"calls": 0, "total_cost_usd": 0.0, "total_tokens": 0}
            by_provider[p]["calls"] += 1
            by_provider[p]["total_cost_usd"] += entry["cost_usd"]
            by_provider[p]["total_tokens"] += entry["input_tokens"] + entry["output_tokens"]
        return by_provider

    def _build_provider_chain(self) -> list[str]:
        chain = [self.primary_provider]
        for p in PROVIDER_PRIORITY:
            if p != self.primary_provider:
                chain.append(p)
        return chain
