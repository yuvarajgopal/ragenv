#!/usr/bin/env python3
"""TeamCity build step — push all .properties and .vmargs files for a service
to the central registry API, then trigger RAG ingest.

Usage:
    python register.py TDVDS
    python register.py TDVDS --data-dir /path/to/data --skip-ingest

TeamCity secure parameters to set:
    REGISTRY_API_URL   https://registry.internal:8001
    REGISTRY_API_KEY   <master key>
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

import requests
from dotenv import load_dotenv

from rag.configio import iter_app

load_dotenv()


def _collect_entries(data_dir: str, app: str) -> list[dict]:
    entries = iter_app(data_dir, app)
    by_file: Counter[str] = Counter(e.source_file for e in entries)
    for name in sorted(by_file):
        cat = next(e.category for e in entries if e.source_file == name)
        print(f"[register] {name}: {by_file[name]} entries  (category={cat})")
    return [
        {
            "prop_key": e.key,
            "value": e.value,
            "category": e.category,
            "source_file": e.source_file,
        }
        for e in entries
    ]


def _post(url: str, key: str, payload: dict) -> dict:
    resp = requests.post(
        url,
        json=payload,
        headers={"X-API-Key": key},
        timeout=15,
        verify=True,
    )
    if not resp.ok:
        raise RuntimeError(f"{resp.status_code} — {resp.text}")
    return resp.json()


def main() -> int:
    parser = argparse.ArgumentParser(description="Push all app properties to the registry API.")
    parser.add_argument("service", help="App/service name, e.g. TDVDS")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--skip-ingest", action="store_true",
                        help="Register properties only; skip RAG ingest trigger.")
    args = parser.parse_args()

    api_url = os.environ.get("REGISTRY_API_URL", "").rstrip("/")
    api_key = os.environ.get("REGISTRY_API_KEY", "")
    if not api_url or not api_key:
        print("error: REGISTRY_API_URL and REGISTRY_API_KEY must be set.", file=sys.stderr)
        return 1

    # --- Step 1: collect and push all properties to DB ---
    try:
        entries = _collect_entries(args.data_dir, args.service)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not entries:
        print("warning: no supported files found — nothing to register.")
        return 0

    print(f"\n[register] pushing {len(entries)} total entries for '{args.service}' → {api_url}")
    try:
        result = _post(f"{api_url}/registry/props", api_key,
                       {"app": args.service, "entries": entries})
        print(f"[register] ✓ {result['registered']} entries stored in DB.")
    except (requests.exceptions.ConnectionError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    # --- Step 2: trigger RAG ingest (embeddings → vector store) ---
    if args.skip_ingest:
        print("[register] skipping RAG ingest (--skip-ingest).")
        return 0

    print(f"[register] triggering RAG ingest for '{args.service}' on registry server…")
    try:
        result = _post(f"{api_url}/ingest", api_key, {"app": args.service})
        print(f"[register] ✓ {result['indexed']} vectors indexed in vector store.")
    except (requests.exceptions.ConnectionError, RuntimeError) as exc:
        print(f"error during ingest: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
