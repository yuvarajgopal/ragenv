"""Parse key=value config files into enriched, embeddable chunks.

Layout: put each application's files in its own sub-directory of DATA_DIR; the
sub-directory name becomes the `app` tag on every chunk from it:

    data/
      orders-service/
        host.properties
        port.properties
      pricing-service/
        host.properties
        ...

Files placed directly in DATA_DIR (no sub-dir) are tagged app="default".

One line of config -> one chunk. The embedded text is a short natural-language
sentence that *includes the app name* (so semantic search separates apps), while
the raw app/key/value/file is kept as metadata for exact, filterable results.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from typing import Any

# filename stem -> human description used to enrich the embedded text
CATEGORY_BY_STEM = {
    "host": "host / server hostnames and addresses",
    "memory": "memory and JVM heap sizing",
    "port": "network ports (http / https)",
    "common": "common application configuration",
}

PROPERTY_EXTS = {".properties"}
VMARGS_EXTS = {".vmargs"}
SUPPORTED_EXTS = PROPERTY_EXTS | VMARGS_EXTS

DEFAULT_APP = "default"


@dataclass
class Chunk:
    id: str                       # "<app>::<file>::<key>" — unique across apps
    text: str                     # natural-language text that gets embedded
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _category_for(stem: str, ext: str) -> str:
    if ext in VMARGS_EXTS:
        return "JVM runtime arguments / VM options"
    return CATEGORY_BY_STEM.get(stem, f"{stem} configuration")


def _describe_vmarg(arg: str) -> str:
    if arg.startswith("-D") and "=" in arg:
        k, v = arg[2:].split("=", 1)
        return f"system property '{k}' set to '{v}'"
    if arg.startswith("-D"):
        return f"system property '{arg[2:]}' enabled"
    if arg.startswith("-Xms"):
        return f"JVM initial heap size set to {arg[4:]}"
    if arg.startswith("-Xmx"):
        return f"JVM maximum heap size set to {arg[4:]}"
    if arg.startswith("-Xss"):
        return f"JVM thread stack size set to {arg[4:]}"
    return f"JVM flag {arg}"


def parse_file(path: str, app: str = DEFAULT_APP) -> list[Chunk]:
    filename = os.path.basename(path)
    stem, ext = os.path.splitext(filename)
    ext = ext.lower()
    category = _category_for(stem, ext)
    chunks: list[Chunk] = []

    with open(path, "r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or line.startswith("#") or line.startswith("!"):
                continue

            if ext in VMARGS_EXTS:
                desc = _describe_vmarg(line)
                text = (
                    f"In application '{app}', file {filename} ({category}), "
                    f"the JVM argument '{line}' means: {desc}."
                )
                chunks.append(Chunk(
                    id=f"{app}::{filename}::{line}",
                    text=text,
                    metadata={
                        "app": app,
                        "file": filename,
                        "category": category,
                        "kind": "vmarg",
                        "arg": line,
                        "lineno": lineno,
                    },
                ))
                continue

            sep = "=" if "=" in line else (":" if ":" in line else None)
            if sep is None:
                continue
            key, value = line.split(sep, 1)
            key, value = key.strip(), value.strip()
            text = (
                f"In application '{app}', file {filename} ({category}), "
                f"the property '{key}' has the value '{value}'."
            )
            chunks.append(Chunk(
                id=f"{app}::{filename}::{key}",
                text=text,
                metadata={
                    "app": app,
                    "file": filename,
                    "category": category,
                    "kind": "property",
                    "key": key,
                    "value": value,
                    "lineno": lineno,
                },
            ))
    return chunks


def app_for(path: str, data_dir: str) -> str:
    """App tag = the first path component below data_dir; 'default' if none."""
    rel = os.path.relpath(os.path.dirname(path), data_dir)
    if rel in (".", ""):
        return DEFAULT_APP
    return rel.split(os.sep)[0]


def parse_directory(data_dir: str) -> list[Chunk]:
    """Recursively parse every supported file, tagging chunks by app sub-dir."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"data directory not found: {data_dir}")

    chunks: list[Chunk] = []
    for root, dirs, files in os.walk(data_dir):
        dirs.sort()
        for name in sorted(files):
            _, ext = os.path.splitext(name)
            if ext.lower() not in SUPPORTED_EXTS:
                continue
            path = os.path.join(root, name)
            chunks.extend(parse_file(path, app=app_for(path, data_dir)))
    return chunks
