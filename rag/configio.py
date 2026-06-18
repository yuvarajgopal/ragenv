"""Shared parsing for key=value configuration files (.properties / .vmargs).

Single source of truth used by both the RAG ingest pipeline (rag.parsing) and
the ops scripts (register.py, getprops.py, gethost.py, deploy.py). Keeping the
file-format rules in one place means a format change is a one-line edit, not a
five-file hunt.
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass

PROPERTY_EXTS = {".properties"}
VMARGS_EXTS = {".vmargs"}
SUPPORTED_EXTS = PROPERTY_EXTS | VMARGS_EXTS

# filename stem -> category tag stored in / queried from the registry DB
CATEGORY_BY_STEM = {
    "host": "host",
    "port": "port",
    "memory": "memory",
    "common": "common",
}


def category_for(stem: str, ext: str) -> str:
    """Ops-side category tag for a file (host/port/memory/common/vmarg/<stem>)."""
    if ext.lower() in VMARGS_EXTS:
        return "vmarg"
    return CATEGORY_BY_STEM.get(stem.lower(), stem.lower())


def is_skippable(line: str) -> bool:
    """True for blank lines and comments (# or !)."""
    return not line or line.startswith("#") or line.startswith("!")


def split_kv(line: str) -> tuple[str, str] | None:
    """Split a property line on '=' or ':'. Returns stripped (key, value) or None."""
    sep = "=" if "=" in line else (":" if ":" in line else None)
    if sep is None:
        return None
    key, value = line.split(sep, 1)
    return key.strip(), value.strip()


@dataclass
class Entry:
    key: str
    value: str
    category: str
    source_file: str


def iter_file(path: str | pathlib.Path) -> list[Entry]:
    """Parse one supported file into entries.

    vmargs lines have no key=value split — the whole line is both key and value.
    """
    path = pathlib.Path(path)
    ext = path.suffix.lower()
    category = category_for(path.stem, ext)
    is_vmargs = ext in VMARGS_EXTS
    entries: list[Entry] = []

    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if is_skippable(line):
                continue
            if is_vmargs:
                entries.append(Entry(line, line, category, path.name))
                continue
            kv = split_kv(line)
            if kv is None:
                continue
            entries.append(Entry(kv[0], kv[1], category, path.name))
    return entries


def iter_app(data_dir: str | pathlib.Path, app: str) -> list[Entry]:
    """Parse every supported file under data_dir/<app>/ into entries."""
    app_dir = pathlib.Path(data_dir) / app
    if not app_dir.is_dir():
        raise FileNotFoundError(f"directory not found: {app_dir}")
    entries: list[Entry] = []
    for path in sorted(app_dir.iterdir()):
        if path.suffix.lower() in SUPPORTED_EXTS:
            entries.extend(iter_file(path))
    return entries


def resolve_hosts(
    data_dir: str | pathlib.Path, app: str, service: str | None = None
) -> list[str]:
    """Host values from <app>/host.properties.

    With `service`, returns only hosts whose key starts with '<service>.'.
    Without it, returns every host in the file.
    """
    props_path = pathlib.Path(data_dir) / app / "host.properties"
    if not props_path.exists():
        raise FileNotFoundError(f"host.properties not found: {props_path}")
    hosts: list[str] = []
    for e in iter_file(props_path):
        if service and not e.key.startswith(f"{service}."):
            continue
        hosts.append(e.value)
    return hosts
