"""FAISS backend. Cosine similarity via inner product on normalised vectors."""
from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from .base import VectorStore, SearchHit


class FaissStore(VectorStore):
    def __init__(self, index_dir: str, dim: int):
        import faiss  # lazy import

        self._faiss = faiss
        self.index_dir = index_dir
        self.dim = dim
        self.index_path = os.path.join(index_dir, "faiss.index")
        self.meta_path = os.path.join(index_dir, "payloads.json")

        self.index = faiss.IndexFlatIP(dim)   # inner product == cosine for unit vectors
        self.ids: list[str] = []
        self.payloads: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.index = self._faiss.IndexFlatIP(self.dim)
        self.ids = []
        self.payloads = []

    def add(self, ids: list[str], vectors: np.ndarray, payloads: list[dict[str, Any]]) -> None:
        vectors = np.asarray(vectors, dtype="float32")
        self.index.add(vectors)
        self.ids.extend(ids)
        self.payloads.extend(payloads)

    def replace_app(self, app: str, ids: list[str], vectors: np.ndarray,
                    payloads: list[dict[str, Any]]) -> None:
        # FAISS flat indexes have no per-vector delete, so rebuild: reconstruct
        # the vectors we want to keep (every app except this one) and re-add them
        # alongside the new vectors for `app`.
        keep_ids: list[str] = []
        keep_payloads: list[dict[str, Any]] = []
        keep_vectors = None
        if self.index.ntotal:
            existing = self.index.reconstruct_n(0, self.index.ntotal)
            keep_rows = [
                i for i, p in enumerate(self.payloads)
                if p["metadata"].get("app") != app
            ]
            keep_ids = [self.ids[i] for i in keep_rows]
            keep_payloads = [self.payloads[i] for i in keep_rows]
            keep_vectors = existing[keep_rows] if keep_rows else None

        self.reset()
        if keep_vectors is not None and len(keep_vectors):
            self.add(keep_ids, keep_vectors, keep_payloads)
        self.add(ids, vectors, payloads)

    def search(self, vector: np.ndarray, k: int, where: dict | None = None) -> list[SearchHit]:
        if self.index.ntotal == 0:
            return []
        vector = np.asarray(vector, dtype="float32").reshape(1, -1)
        # With a metadata filter we over-fetch (scan all) and keep the first k
        # that match; FAISS has no native payload filtering.
        search_k = self.index.ntotal if where else min(k, self.index.ntotal)
        scores, idxs = self.index.search(vector, search_k)
        hits: list[SearchHit] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            payload = self.payloads[idx]
            meta = payload["metadata"]
            if where and not all(meta.get(kk) == vv for kk, vv in where.items()):
                continue
            hits.append(SearchHit(
                id=self.ids[idx],
                score=float(score),
                text=payload["text"],
                metadata=meta,
            ))
            if len(hits) >= k:
                break
        return hits

    def save(self) -> None:
        os.makedirs(self.index_dir, exist_ok=True)
        self._faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "w", encoding="utf-8") as fh:
            json.dump(
                {"dim": self.dim, "ids": self.ids, "payloads": self.payloads},
                fh,
                ensure_ascii=False,
            )

    def load(self) -> None:
        if not (os.path.exists(self.index_path) and os.path.exists(self.meta_path)):
            raise FileNotFoundError(
                f"no FAISS index found in {self.index_dir!r}. Run `ingest` first."
            )
        with open(self.meta_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        stored_dim = data["dim"]
        if stored_dim != self.dim:
            raise ValueError(
                f"embedding dimension mismatch: index was built with dim={stored_dim} "
                f"but the current embedder produces dim={self.dim}. The embedding "
                f"model changed — run a full re-ingest to rebuild the index."
            )
        self.index = self._faiss.read_index(self.index_path)
        self.ids = data["ids"]
        self.payloads = data["payloads"]

    def count(self) -> int:
        return self.index.ntotal
