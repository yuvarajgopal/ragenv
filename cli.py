#!/usr/bin/env python3
"""Command-line entrypoint for the config RAG.

    python cli.py ingest                 # build the index from DATA_DIR
    python cli.py query "https port?"    # raw semantic retrieval (no LLM)
    python cli.py ask   "https port?"    # agentic answer (uses Claude)
    python cli.py chat                   # interactive agentic chat
"""
from __future__ import annotations

import argparse
import os
import sys

from rag.config import get_settings


def cmd_ingest(args: argparse.Namespace) -> int:
    release_version = args.release_version or os.environ.get("RELEASE_VERSION")
    if args.if_changed:
        from rag.ingest import ingest_if_changed
        n = ingest_if_changed(release_version=release_version)
        if n == -1:
            print(f"[ingest] index already at version={release_version}; nothing to do.")
        return 0
    from rag.ingest import ingest
    ingest(app=args.app, release_version=release_version)
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    from rag.retriever import Retriever
    retriever = Retriever()
    if args.list_apps:
        apps = retriever.list_apps()
        print("apps in index:", ", ".join(apps) if apps else "(none)")
        return 0
    hits = retriever.search(args.question, k=args.k, app=args.app)
    if not hits:
        print("No results. Did you run `ingest`?")
        return 1
    for i, h in enumerate(hits, 1):
        print(f"\n[{i}] score={h.score:.4f}  app={h.metadata.get('app')}  ({h.metadata.get('file')})")
        print(f"    {h.text}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    from rag.agent import RagAgent
    agent = RagAgent()
    result = agent.ask(args.question, verbose=args.verbose)
    print(f"\n{result.answer}\n")
    print(f"--- {result.steps} step(s), {len(result.searches)} search(es) ---")
    return 0


def cmd_chat(args: argparse.Namespace) -> int:
    from rag.agent import RagAgent
    agent = RagAgent()
    print("Config RAG chat. Ctrl-C or 'exit' to quit.\n")
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if q.lower() in {"exit", "quit"}:
            return 0
        if not q:
            continue
        result = agent.ask(q, verbose=args.verbose)
        print(f"\nbot> {result.answer}\n")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Agentic RAG over config files")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="parse DATA_DIR and (re)build the vector index")
    p_ingest.add_argument("--app", default=None,
                          help="re-embed only this app (incremental); omit to rebuild all")
    p_ingest.add_argument("--release-version", default=None,
                          help="stamp the index with this build id (defaults to $RELEASE_VERSION)")
    p_ingest.add_argument("--if-changed", action="store_true",
                          help="container startup: rebuild only if release version differs")

    p_query = sub.add_parser("query", help="raw semantic retrieval (no LLM)")
    p_query.add_argument("question", nargs="?", default="", help="question (omit with --list-apps)")
    p_query.add_argument("-k", type=int, default=None, help="number of results")
    p_query.add_argument("--app", default=None, help="restrict results to this app")
    p_query.add_argument("--list-apps", action="store_true", help="list apps in the index and exit")

    p_ask = sub.add_parser("ask", help="agentic answer (uses Claude)")
    p_ask.add_argument("question")
    p_ask.add_argument("-v", "--verbose", action="store_true")

    p_chat = sub.add_parser("chat", help="interactive agentic chat")
    p_chat.add_argument("-v", "--verbose", action="store_true")

    p_ingest.set_defaults(func=cmd_ingest)
    p_query.set_defaults(func=cmd_query)
    p_ask.set_defaults(func=cmd_ask)
    p_chat.set_defaults(func=cmd_chat)

    args = parser.parse_args()

    # surface key config so users see which backend is active
    s = get_settings()
    if args.command in {"ingest", "query", "ask", "chat"}:
        print(f"[config] vector_backend={s.vector_backend} "
              f"embedding_provider={s.embedding_provider} data_dir={s.data_dir}")

    try:
        return args.func(args)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
