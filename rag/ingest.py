"""Onboard config files -> chunks -> embeddings -> vector store."""
from __future__ import annotations

from .config import Settings, get_settings
from .embeddings import get_embedder
from .parsing import parse_directory
from .vectorstores import get_vector_store


def ingest(settings: Settings | None = None, verbose: bool = True,
           app: str | None = None) -> int:
    """Build (or update) the vector index from config files.

    With `app`, only that application's chunks are re-embedded and its existing
    vectors are replaced in place — other apps are left untouched. Without it,
    the whole index is rebuilt from scratch. Returns the number of chunks
    indexed this run.
    """
    settings = settings or get_settings()

    if verbose:
        scope = f"app '{app}'" if app else "all apps"
        print(f"[ingest] reading config files from {settings.data_dir} ({scope})")
    chunks = parse_directory(settings.data_dir)
    if app:
        chunks = [c for c in chunks if c.metadata.get("app") == app]
    if not chunks:
        target = f"app '{app}' in " if app else ""
        raise RuntimeError(
            f"no chunks parsed from {target}{settings.data_dir}. "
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
    ids = [c.id for c in chunks]
    payloads = [{"text": c.text, "metadata": c.metadata} for c in chunks]
    if app:
        # incremental: load the current index, then swap out just this app
        try:
            store.load()
        except FileNotFoundError:
            pass  # first ingest for this backend — replace_app starts from empty
        store.replace_app(app, ids, vectors, payloads)
    else:
        store.reset()
        store.add(ids=ids, vectors=vectors, payloads=payloads)
    store.save()

    # Report what we indexed this run rather than store.count(): managed backends
    # (e.g. Azure AI Search) report document counts with eventual consistency, so
    # a count() right after upload can be stale.
    if verbose:
        print(f"[ingest] done. {len(chunks)} chunks indexed.")
    return len(chunks)
