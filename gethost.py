#!/usr/bin/env python3
"""Resolve hostnames for an app/service from local host.properties.
Prints one host per line — shell-friendly.

Usage:
    python gethost.py TDVDS                    # all hosts for TDVDS
    python gethost.py TDVDS trade-service      # trade-service hosts only
    python gethost.py TDVDS refdata-service    # refdata-service hosts only

Shell usage:
    HOSTS=$(python gethost.py TDVDS trade-service)
    for HOST in $HOSTS; do scp artifact.tgz $HOST:/tmp/; done
"""
from __future__ import annotations

import argparse
import pathlib
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Resolve hosts from local host.properties.")
    parser.add_argument("app", help="App name, e.g. TDVDS")
    parser.add_argument("service", nargs="?", default=None,
                        help="Service prefix, e.g. trade-service. Omit for all hosts.")
    parser.add_argument("--data-dir", default="./data")
    args = parser.parse_args()

    props_path = pathlib.Path(args.data_dir) / args.app / "host.properties"
    if not props_path.exists():
        print(f"error: {props_path} not found.", file=sys.stderr)
        return 1

    found = False
    with open(props_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("!") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip()
            if args.service and not key.startswith(f"{args.service}."):
                continue
            print(value)
            found = True

    if not found:
        label = f"app='{args.app}'" + (f", service='{args.service}'" if args.service else "")
        print(f"error: no hosts found for {label} in {props_path}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
