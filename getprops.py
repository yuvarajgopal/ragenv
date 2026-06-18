#!/usr/bin/env python3
"""Retrieve property values from local config files.
Local equivalent of GET /registry/props — no API call, no network.

Usage:
    python getprops.py TDVDS                          # all properties
    python getprops.py TDVDS --category port          # port entries only
    python getprops.py TDVDS --category memory        # memory entries only
    python getprops.py TDVDS --key trade-service.PORT # one specific key

Output: key=value  (one per line)
"""
from __future__ import annotations

import argparse
import pathlib
import sys

PROPERTY_EXTS = {".properties"}
VMARGS_EXTS   = {".vmargs"}
SUPPORTED_EXTS = PROPERTY_EXTS | VMARGS_EXTS

CATEGORY_BY_STEM = {
    "host"  : "host",
    "port"  : "port",
    "memory": "memory",
    "common": "common",
}


def _category(stem: str, ext: str) -> str:
    if ext in VMARGS_EXTS:
        return "vmarg"
    return CATEGORY_BY_STEM.get(stem, stem)


def _parse(path: pathlib.Path) -> list[tuple[str, str, str]]:
    """Return list of (prop_key, value, category) from a single file."""
    stem, ext = path.stem.lower(), path.suffix.lower()
    category  = _category(stem, ext)
    rows: list[tuple[str, str, str]] = []

    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("!"):
                continue
            if ext in VMARGS_EXTS:
                rows.append((line, line, category))
                continue
            sep = "=" if "=" in line else (":" if ":" in line else None)
            if sep is None:
                continue
            key, value = line.split(sep, 1)
            rows.append((key.strip(), value.strip(), category))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Retrieve properties from local config files.")
    parser.add_argument("app", help="App name, e.g. TDVDS")
    parser.add_argument("--category", default=None,
                        help="Filter by category: host, port, memory, vmarg, common")
    parser.add_argument("--key", default=None,
                        help="Return value for one specific prop_key")
    parser.add_argument("--data-dir", default="./data")
    args = parser.parse_args()

    app_dir = pathlib.Path(args.data_dir) / args.app
    if not app_dir.is_dir():
        print(f"error: directory not found: {app_dir}", file=sys.stderr)
        return 1

    found = False
    for path in sorted(app_dir.iterdir()):
        if path.suffix.lower() not in SUPPORTED_EXTS:
            continue
        for key, value, category in _parse(path):
            if args.category and category != args.category:
                continue
            if args.key and key != args.key:
                continue
            print(f"{key}={value}")
            found = True

    if not found:
        label = f"app='{args.app}'"
        if args.category:
            label += f", category='{args.category}'"
        if args.key:
            label += f", key='{args.key}'"
        print(f"error: no properties found for {label}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
