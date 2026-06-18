"""Pluggable LLM providers for the agent (tool-calling).

Switch provider via LLM_PROVIDER in .env:
  - "anthropic"  -> Claude (default for now)
  - "openai"     -> any OpenAI-compatible endpoint: OpenAI, Azure OpenAI,
                    GitHub Models / Copilot, local gateways, etc.

The agent talks to a *normalized* message format so the loop in agent.py never
needs to know which provider is active. Each provider converts that normalized
history to its native API shape on every call.

Normalized message history entries:
  {"role": "user", "content": <str>}
  {"role": "assistant", "text": <str>, "tool_calls": [ToolCall, ...]}
  {"role": "tool", "results": [{"tool_call_id": <str>, "content": <str>}, ...]}
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from .config import Settings


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMTurn:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)

    @property
    def wants_tool(self) -> bool:
        return bool(self.tool_calls)


class LLMProvider(ABC):
    @abstractmethod
    def chat(self, system: str, messages: list[dict], tools: list[ToolSpec]) -> LLMTurn:
        """One model turn over the normalized message history."""


# --------------------------------------------------------------------------- #
# Anthropic (Claude)
# --------------------------------------------------------------------------- #
class AnthropicProvider(LLMProvider):
    def __init__(self, settings: Settings):
        from anthropic import Anthropic  # lazy import

        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY must be set for LLM_PROVIDER=anthropic")
        self.client = Anthropic(api_key=settings.anthropic_api_key)
        self.model = settings.agent_model or "claude-sonnet-4-6"
        self.max_tokens = settings.agent_max_tokens

    def _to_native(self, messages: list[dict]) -> list[dict]:
        out: list[dict] = []
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                content: list[dict] = []
                if m.get("text"):
                    content.append({"type": "text", "text": m["text"]})
                for tc in m.get("tool_calls", []):
                    content.append({
                        "type": "tool_use",
                        "id": tc.id,
                        "name": tc.name,
                        "input": tc.arguments,
                    })
                out.append({"role": "assistant", "content": content})
            elif m["role"] == "tool":
                content = [
                    {"type": "tool_result", "tool_use_id": r["tool_call_id"], "content": r["content"]}
                    for r in m["results"]
                ]
                out.append({"role": "user", "content": content})
        return out

    def chat(self, system: str, messages: list[dict], tools: list[ToolSpec]) -> LLMTurn:
        native_tools = [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in tools
        ]
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            tools=native_tools,
            messages=self._to_native(messages),
        )
        turn = LLMTurn()
        for block in resp.content:
            if block.type == "text":
                turn.text += block.text
            elif block.type == "tool_use":
                turn.tool_calls.append(ToolCall(id=block.id, name=block.name, arguments=block.input))
        return turn


# --------------------------------------------------------------------------- #
# OpenAI-compatible (OpenAI, Azure OpenAI, GitHub Models / Copilot, gateways)
# --------------------------------------------------------------------------- #
class OpenAICompatProvider(LLMProvider):
    def __init__(self, settings: Settings):
        from openai import OpenAI  # lazy import

        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY must be set for LLM_PROVIDER=openai")
        # Pass base_url explicitly (default to public OpenAI) so a blank
        # OPENAI_BASE_URL in the environment can't be picked up as an invalid URL.
        base_url = settings.openai_base_url or "https://api.openai.com/v1"
        self.client = OpenAI(api_key=settings.openai_api_key, base_url=base_url)
        # OPENAI_MODEL wins; else AGENT_MODEL (if not a Claude default); else fallback
        model = settings.openai_model or settings.agent_model
        if not model or model.startswith("claude"):
            model = "gpt-4o-mini"
        self.model = model
        self.max_tokens = settings.agent_max_tokens

    def _to_native(self, system: str, messages: list[dict]) -> list[dict]:
        out: list[dict] = [{"role": "system", "content": system}]
        for m in messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["content"]})
            elif m["role"] == "assistant":
                msg: dict = {"role": "assistant", "content": m.get("text") or None}
                if m.get("tool_calls"):
                    msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                        }
                        for tc in m["tool_calls"]
                    ]
                out.append(msg)
            elif m["role"] == "tool":
                for r in m["results"]:
                    out.append({
                        "role": "tool",
                        "tool_call_id": r["tool_call_id"],
                        "content": r["content"],
                    })
        return out

    def chat(self, system: str, messages: list[dict], tools: list[ToolSpec]) -> LLMTurn:
        native_tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                },
            }
            for t in tools
        ]
        resp = self.client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            tools=native_tools,
            messages=self._to_native(system, messages),
        )
        choice = resp.choices[0].message
        turn = LLMTurn(text=choice.content or "")
        for tc in (choice.tool_calls or []):
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            turn.tool_calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))
        return turn


# --------------------------------------------------------------------------- #
# Ollama  (local open-source LLM — OpenAI-compatible API)
# --------------------------------------------------------------------------- #
class OllamaProvider(OpenAICompatProvider):
    """Runs any Ollama model locally. No API key required.

    Install Ollama: https://ollama.com
    Pull a model:   ollama pull llama3.2
    Set in .env:    LLM_PROVIDER=ollama  AGENT_MODEL=llama3.2
    """

    def __init__(self, settings: Settings):
        from openai import OpenAI  # lazy import

        base_url = settings.openai_base_url or "http://localhost:11434/v1"
        self.client = OpenAI(api_key="ollama", base_url=base_url)
        self.model = settings.agent_model or "llama3.2"
        self.max_tokens = settings.agent_max_tokens


def get_llm_provider(settings: Settings) -> LLMProvider:
    provider = settings.llm_provider
    if provider == "anthropic":
        return AnthropicProvider(settings)
    if provider == "openai":
        return OpenAICompatProvider(settings)
    if provider == "ollama":
        return OllamaProvider(settings)
    raise ValueError(f"unknown LLM_PROVIDER: {provider!r}  (choices: anthropic, openai, ollama)")
