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
import pathlib
import sys

import requests
from dotenv import load_dotenv

load_dotenv()

PROPERTY_EXTS = {".properties"}
VMARGS_EXTS = {".vmargs"}
SUPPORTED_EXTS = PROPERTY_EXTS | VMARGS_EXTS

# Maps filename stem to category tag stored in the DB
CATEGORY_BY_STEM = {
    "host": "host",
    "port": "port",
    "memory": "memory",
    "common": "common",
}


def _category(stem: str, ext: str) -> str:
    if ext in VMARGS_EXTS:
        return "vmarg"
    return CATEGORY_BY_STEM.get(stem, stem)


def _parse_file(path: pathlib.Path) -> list[dict]:
    stem = path.stem.lower()
    ext = path.suffix.lower()
    category = _category(stem, ext)
    entries = []

    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("!"):
                continue

            if ext in VMARGS_EXTS:
                # vmargs have no key=value split — the whole line is both key and value
                entries.append({
                    "prop_key": line,
                    "value": line,
                    "category": category,
                    "source_file": path.name,
                })
                continue

            sep = "=" if "=" in line else (":" if ":" in line else None)
            if sep is None:
                continue
            key, value = line.split(sep, 1)
            entries.append({
                "prop_key": key.strip(),
                "value": value.strip(),
                "category": category,
                "source_file": path.name,
            })
    return entries


def _collect_entries(app_dir: pathlib.Path) -> list[dict]:
    all_entries: list[dict] = []
    for path in sorted(app_dir.iterdir()):
        if path.suffix.lower() not in SUPPORTED_EXTS:
            continue
        entries = _parse_file(path)
        print(f"[register] {path.name}: {len(entries)} entries  (category={_category(path.stem.lower(), path.suffix.lower())})")
        all_entries.extend(entries)
    return all_entries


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

    app_dir = pathlib.Path(args.data_dir) / args.service
    if not app_dir.is_dir():
        print(f"error: directory not found: {app_dir}", file=sys.stderr)
        return 1

    # --- Step 1: collect and push all properties to DB ---
    entries = _collect_entries(app_dir)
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

    print("[register] triggering RAG ingest on registry server…")
    try:
        result = _post(f"{api_url}/ingest", api_key, {})
        print(f"[register] ✓ {result['indexed']} vectors indexed in vector store.")
    except (requests.exceptions.ConnectionError, RuntimeError) as exc:
        print(f"error during ingest: {exc}", file=sys.stderr)
        return 1

    return 0
if __name__ == "__main__":
    raise SystemExit(main())
