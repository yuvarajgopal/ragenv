"""Onboard config files -> chunks -> embeddings -> vector store."""
from __future__ import annotations

from .config import Settings, get_settings
from .embeddings import get_embedder
from .parsing import parse_directory
from .vectorstores import get_vector_store


def ingest(settings: Settings | None = None, verbose: bool = True) -> int:
    settings = settings or get_settings()

    if verbose:
        print(f"[ingest] reading config files from {settings.data_dir}")
    chunks = parse_directory(settings.data_dir)
    if not chunks:
        raise RuntimeError(
            f"no chunks parsed from {settings.data_dir}. "
            "Add .properties / .vmargs files first."
        )
    if verbose:
        files = sorted({c.metadata["file"] for c in chunks})
        print(f"[ingest] {len(chunks)} chunks from {len(files)} files: {', '.join(files)}")

    if verbose:
        print(f"[ingest] embedding with provider={settings.embedding_provider}")
    embedder = get_embedder(settings)
    vectors = embedder.embed([c.text for c in chunks])

    if verbose:
        print(f"[ingest] writing to vector backend={settings.vector_backend} (dim={embedder.dim})")
    store = get_vector_store(settings, dim=embedder.dim)
    store.reset()
    store.add(
        ids=[c.id for c in chunks],
        vectors=vectors,
        payloads=[{"text": c.text, "metadata": c.metadata} for c in chunks],
    )
    store.save()

    if verbose:
        print(f"[ingest] done. {store.count()} vectors indexed.")
    return store.count()
