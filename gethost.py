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
import sys

from rag.configio import resolve_hosts


def main() -> int:
    parser = argparse.ArgumentParser(description="Resolve hosts from local host.properties.")
    parser.add_argument("app", help="App name, e.g. TDVDS")
    parser.add_argument("service", nargs="?", default=None,
                        help="Service prefix, e.g. trade-service. Omit for all hosts.")
    parser.add_argument("--data-dir", default="./data")
    args = parser.parse_args()

    try:
        hosts = resolve_hosts(args.data_dir, args.app, args.service)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    for host in hosts:
        print(host)

    if not hosts:
        label = f"app='{args.app}'" + (f", service='{args.service}'" if args.service else "")
        print(f"error: no hosts found for {label}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
