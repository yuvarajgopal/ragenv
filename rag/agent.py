"""Agentic RAG loop (provider-agnostic).

The LLM is given a `search_config` tool. Instead of a single fixed
retrieve->answer pass, the agent decides *when* and *how often* to search,
can reformulate queries, and only answers once it has the evidence it needs.
Every answer is grounded in retrieved chunks and cites the source file.

The active LLM (Anthropic / OpenAI-compatible) is chosen in .env via
LLM_PROVIDER; this module never touches a vendor SDK directly.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from .config import Settings, get_settings
from .llm import ToolSpec, get_llm_provider
from .logging_config import get_logger
from .retriever import Retriever

log = get_logger("rag.agent")

SYSTEM_PROMPT = """You are a configuration assistant for a set of Java service \
config files (.properties and .vmargs). Answer questions about hostnames, ports, \
memory/heap settings, JVM arguments and other properties.

Each config entry belongs to a specific application (the `app` tag). The same \
key (e.g. refdata-service.REF-SERVER) can exist in many apps with different values.

Rules:
- ALWAYS use the `search_config` tool to find facts before answering. Never guess.
- If the question is about a specific application, pass its name as the `app`
  argument to filter results to that app. Use the exact app name.
- You may call the tool multiple times (e.g. once per app) to gather all facts.
- Base your answer ONLY on retrieved chunks. If the answer is not in the results, say so.
- Always state which app a value belongs to, plus the source file and exact key/value.
- Be concise and precise."""

SEARCH_TOOL = ToolSpec(
    name="search_config",
    description=(
        "Semantic search over the ingested configuration files. "
        "Returns the most relevant config entries (file, key, value)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What to look for, e.g. 'https port for REF-SERVER'.",
            },
            "app": {
                "type": "string",
                "description": "Optional: restrict the search to this application.",
            },
            "top_k": {
                "type": "integer",
                "description": "How many results to return (default 5).",
            },
        },
        "required": ["query"],
    },
)


@dataclass
class AgentResult:
    answer: str
    steps: int
    searches: list[dict]   # [{query, results:[...]}]


class RagAgent:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.llm = get_llm_provider(self.settings)
        self.retriever = Retriever(self.settings)

    def _run_search(self, query: str, top_k: int | None, app: str | None = None) -> dict:
        hits = self.retriever.search(query, k=top_k or self.settings.top_k, app=app)
        results = [
            {
                "app": h.metadata.get("app"),
                "file": h.metadata.get("file"),
                "key": h.metadata.get("key") or h.metadata.get("arg"),
                "value": h.metadata.get("value"),
                "text": h.text,
                "score": round(h.score, 4),
            }
            for h in hits
        ]
        return {"query": query, "app": app, "results": results}

    def ask(self, question: str, verbose: bool = False) -> AgentResult:
        messages: list[dict] = [{"role": "user", "content": question}]
        searches: list[dict] = []

        system = SYSTEM_PROMPT
        apps = self.retriever.list_apps()
        if apps:
            system += "\n\nApplications available in the index (use as the `app` " \
                      "argument): " + ", ".join(apps) + "."

        for step in range(1, self.settings.agent_max_steps + 1):
            turn = self.llm.chat(system, messages, [SEARCH_TOOL])

            if turn.wants_tool:
                messages.append({
                    "role": "assistant",
                    "text": turn.text,
                    "tool_calls": turn.tool_calls,
                })
                results = []
                for tc in turn.tool_calls:
                    search = self._run_search(
                        tc.arguments.get("query", ""),
                        tc.arguments.get("top_k"),
                        tc.arguments.get("app"),
                    )
                    searches.append(search)
                    if verbose:
                        log.info("search: %r -> %d hits",
                                 search["query"], len(search["results"]))
                    results.append({
                        "tool_call_id": tc.id,
                        "content": json.dumps(search["results"]),
                    })
                messages.append({"role": "tool", "results": results})
                continue

            return AgentResult(answer=turn.text.strip(), steps=step, searches=searches)

        return AgentResult(
            answer="Reached step limit without producing a final answer.",
            steps=self.settings.agent_max_steps,
            searches=searches,
        )
