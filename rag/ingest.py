"""Onboard config files -> chunks -> embeddings -> vector store.

The RAG container indexes the property files (pulled from Nexus) on startup.
`ingest_if_changed` makes that startup cheap and deterministic: the index is
stamped with the build's release_version, so a restart on the same version
just loads the existing index instead of re-embedding everything.
"""
from __future__ import annotations

import json
import os

from .config import Settings, get_settings
from .embeddings import get_embedder
from .logging_config import get_logger
from .parsing import Chunk, parse_directory
from .vectorstores import get_vector_store

log = get_logger("rag.ingest")

_VERSION_FILE = "index_version.json"


def _version_path(settings: Settings) -> str:
    return os.path.join(settings.index_dir, _VERSION_FILE)


def read_index_version(settings: Settings) -> dict | None:
    """Return the {release_version, embedding_*} the current index was built with."""
    path = _version_path(settings)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _write_index_version(settings: Settings, release_version: str | None) -> None:
    os.makedirs(settings.index_dir, exist_ok=True)
    with open(_version_path(settings), "w", encoding="utf-8") as fh:
        json.dump({
            "release_version": release_version,
            "embedding_provider": settings.embedding_provider,
            "embedding_model": settings.embedding_model,
        }, fh)


def ingest_chunks(chunks: list[Chunk], settings: Settings, *,
                  app: str | None = None, release_version: str | None = None) -> int:
    """Embed the given chunks and write them to the vector store.

    With `app`, only that app's vectors are replaced (incremental); otherwise the
    whole index is rebuilt. Returns the number of chunks indexed.
    """
    log.info("embedding %d chunks with provider=%s", len(chunks), settings.embedding_provider)
    embedder = get_embedder(settings)
    vectors = embedder.embed([c.text for c in chunks])

    log.info("writing to vector backend=%s (dim=%d)", settings.vector_backend, embedder.dim)
    store = get_vector_store(settings, dim=embedder.dim)
    ids = [c.id for c in chunks]
    payloads = [{"text": c.text, "metadata": c.metadata} for c in chunks]
    if app:
        try:
            store.load()
        except FileNotFoundError:
            pass  # first ingest — replace_app starts from empty
        store.replace_app(app, ids, vectors, payloads)
    else:
        store.reset()
        store.add(ids=ids, vectors=vectors, payloads=payloads)
    store.save()
    _write_index_version(settings, release_version)

    # Report what we indexed this run rather than store.count(): managed backends
    # (e.g. Azure AI Search) report counts with eventual consistency.
    log.info("ingest done: %d chunks indexed (version=%s)", len(chunks), release_version)
    return len(chunks)


def ingest(settings: Settings | None = None, verbose: bool = True,
           app: str | None = None, release_version: str | None = None) -> int:
    """Build (or update) the vector index from config files in DATA_DIR.

    With `app`, only that application is re-embedded; other apps are untouched.
    `release_version` stamps the index for drift detection.
    """
    settings = settings or get_settings()

    scope = f"app '{app}'" if app else "all apps"
    log.info("reading config files from %s (%s)", settings.data_dir, scope)
    chunks = parse_directory(settings.data_dir)
    if app:
        chunks = [c for c in chunks if c.metadata.get("app") == app]
    if not chunks:
        target = f"app '{app}' in " if app else ""
        raise RuntimeError(
            f"no chunks parsed from {target}{settings.data_dir}. "
            "Add .properties / .vmargs files first."
        )
    files = sorted({c.metadata["file"] for c in chunks})
    log.info("%d chunks from %d files: %s", len(chunks), len(files), ", ".join(files))

    # incremental ingest must keep the existing index version stamp
    if app and release_version is None:
        existing = read_index_version(settings)
        release_version = existing.get("release_version") if existing else None

    return ingest_chunks(chunks, settings, app=app, release_version=release_version)


def ingest_if_changed(settings: Settings | None = None,
                      release_version: str | None = None) -> int:
    """Container-startup ingest: rebuild only if the index version differs.

    Returns the number of chunks indexed, or -1 if the index was already current.
    """
    settings = settings or get_settings()
    current = read_index_version(settings)
    if (current
            and release_version is not None
            and current.get("release_version") == release_version
            and current.get("embedding_model") == settings.embedding_model):
        log.info("index already at version=%s — skipping re-ingest", release_version)
        return -1
    return ingest(settings, release_version=release_version)
