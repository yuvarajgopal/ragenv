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
import sys

from rag.configio import iter_app


def main() -> int:
    parser = argparse.ArgumentParser(description="Retrieve properties from local config files.")
    parser.add_argument("app", help="App name, e.g. TDVDS")
    parser.add_argument("--category", default=None,
                        help="Filter by category: host, port, memory, vmarg, common")
    parser.add_argument("--key", default=None,
                        help="Return value for one specific prop_key")
    parser.add_argument("--data-dir", default="./data")
    args = parser.parse_args()

    try:
        entries = iter_app(args.data_dir, args.app)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    found = False
    for e in entries:
        if args.category and e.category != args.category:
            continue
        if args.key and e.key != args.key:
            continue
        print(f"{e.key}={e.value}")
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
