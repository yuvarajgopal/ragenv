#!/usr/bin/env python3
"""TeamCity build step — parse an app's .properties / .vmargs files and push
them to the central registry API (Azure SQL) as a structured, meaningful
payload (app -> service -> category -> key/value).

This is the *only* writer of the property registry. It does NOT build the RAG
index: the RAG container indexes the same files from the Nexus artifact on
startup. Both derive from the same git commit, stamped with --release-version,
so the DB and the index never drift.

Usage:
    python register.py TDVDS --release-version $BUILD_VCS_NUMBER
    python register.py --all --release-version $BUILD_VCS_NUMBER
    python register.py TDVDS --data-dir /path/to/data

TeamCity secure parameters to set:
    REGISTRY_API_URL   https://registry.internal:8001
    REGISTRY_API_KEY   <master key>
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys

import requests
from dotenv import load_dotenv

from rag.configio import SUPPORTED_EXTS, build_payload, iter_app

load_dotenv()


def _git_sha() -> str:
    """Best-effort current commit SHA, for stamping the release version."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def _discover_apps(data_dir: str) -> list[str]:
    """App dirs = sub-directories of data_dir that contain supported files."""
    root = pathlib.Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"data directory not found: {root}")
    apps = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and any(p.suffix.lower() in SUPPORTED_EXTS for p in child.iterdir()):
            apps.append(child.name)
    return apps


def _post(url: str, key: str, payload: dict) -> dict:
    resp = requests.post(
        url, json=payload, headers={"X-API-Key": key}, timeout=15, verify=True,
    )
    if not resp.ok:
        raise RuntimeError(f"{resp.status_code} — {resp.text}")
    return resp.json()


def _register_app(api_url: str, api_key: str, data_dir: str, app: str,
                  release_version: str) -> int:
    entries = iter_app(data_dir, app)
    if not entries:
        print(f"[register] {app}: no supported files — skipping.")
        return 0
    payload = build_payload(app, entries, release_version=release_version)
    n_services = len(payload["services"])
    print(f"[register] {app}: {len(entries)} entries across {n_services} service(s) "
          f"→ {api_url}")
    result = _post(f"{api_url}/registry/props", api_key, payload)
    print(f"[register] ✓ {app}: {result.get('registered', '?')} rows upserted, "
          f"{result.get('deleted', 0)} stale removed.")
    return result.get("registered", 0)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Push structured app properties to the registry API.")
    parser.add_argument("app", nargs="?", default=None,
                        help="App name, e.g. TDVDS. Omit with --all.")
    parser.add_argument("--all", action="store_true",
                        help="Register every app found under --data-dir.")
    parser.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "./data"))
    parser.add_argument("--release-version",
                        default=os.environ.get("RELEASE_VERSION") or _git_sha(),
                        help="Build/commit identifier stamped on every row "
                             "(defaults to $RELEASE_VERSION or the git SHA).")
    args = parser.parse_args()

    if not args.app and not args.all:
        print("error: provide an app name or --all.", file=sys.stderr)
        return 1

    api_url = os.environ.get("REGISTRY_API_URL", "").rstrip("/")
    api_key = os.environ.get("REGISTRY_API_KEY", "")
    if not api_url or not api_key:
        print("error: REGISTRY_API_URL and REGISTRY_API_KEY must be set.", file=sys.stderr)
        return 1
    if not args.release_version:
        print("error: no --release-version and could not determine git SHA. "
              "Drift detection needs a version stamp.", file=sys.stderr)
        return 1

    try:
        apps = _discover_apps(args.data_dir) if args.all else [args.app]
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"[register] release_version={args.release_version}  apps={', '.join(apps)}")
    failed: list[str] = []
    for app in apps:
        try:
            _register_app(api_url, api_key, args.data_dir, app, args.release_version)
        except FileNotFoundError as exc:
            print(f"error: {exc}", file=sys.stderr)
            failed.append(app)
        except (requests.exceptions.ConnectionError, RuntimeError) as exc:
            print(f"error registering {app}: {exc}", file=sys.stderr)
            failed.append(app)

    if failed:
        print(f"[register] FAILED: {', '.join(failed)}", file=sys.stderr)
        return 1
    print("[register] all apps registered.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
