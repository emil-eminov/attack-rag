"""Retrievers: BM25 (keyword), dense embeddings (semantic) and a hybrid of both.

All retrievers score chunks, then roll chunk scores up to techniques (best chunk
wins), so results are one row per ATT&CK technique.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .corpus import Chunk

_TOKEN = re.compile(r"t\d{4}(?:\.\d{3})?|[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be by can for from has have in into is it its may of on or that the "
    "their them these this to use used uses using was were which with".split()
)
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class Hit:
    tid: str
    score: float
    text: str  # best-matching chunk for this technique


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 5) -> list[Hit]: ...


def _rollup(chunks: list[Chunk], scores: np.ndarray, k: int) -> list[Hit]:
    best: dict[str, Hit] = {}
    for i in np.argsort(-scores):
        c = chunks[i]
        if c.tid not in best:
            best[c.tid] = Hit(c.tid, float(scores[i]), c.text)
            if len(best) == k:
                break
    return list(best.values())


class BM25:
    """Okapi BM25 written out in full, no search library."""

    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.docs = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg_len = float(self.lengths.mean())
        df = Counter(term for d in self.docs for term in d)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.docs))
        norm = self.k1 * (1 - self.b + self.b * self.lengths / self.avg_len)
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            tf = np.array([d.get(term, 0) for d in self.docs], dtype=float)
            out += idf * tf * (self.k1 + 1) / (tf + norm)
        return out

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return _rollup(self.chunks, self.scores(query), k)


class Dense:
    """Sentence-embedding retriever (needs the optional sentence-transformers extra).

    Chunk embeddings are cached on disk, keyed by model name and corpus content.
    """

    name = "dense"

    def __init__(self, chunks: list[Chunk], model: str = DEFAULT_MODEL, cache_dir: str | Path | None = None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover - depends on optional install
            raise RuntimeError("dense retrieval needs: pip install 'attack-rag[dense]'") from e
        self.chunks = chunks
        self.model = SentenceTransformer(model)
        digest = hashlib.sha256((model + "".join(c.text for c in chunks)).encode()).hexdigest()[:16]
        cache = Path(cache_dir) / f"emb-{digest}.npy" if cache_dir else None
        if cache and cache.exists():
            self.matrix = np.load(cache)
        else:
            self.matrix = self.model.encode(
                [c.text for c in chunks], batch_size=64, normalize_embeddings=True, show_progress_bar=False
            )
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache, self.matrix)

    def scores(self, query: str) -> np.ndarray:
        q = self.model.encode([query], normalize_embeddings=True)[0]
        return self.matrix @ q

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return _rollup(self.chunks, self.scores(query), k)


class Hybrid:
    """Reciprocal Rank Fusion: score = sum over retrievers of 1 / (rrf_k + rank).

    Rank-based, so BM25 scores and cosine similarities never need to be put on
    the same scale.
    """

    name = "hybrid"

    def __init__(self, retrievers: list[Retriever], rrf_k: int = 60, depth: int = 50):
        self.retrievers, self.rrf_k, self.depth = retrievers, rrf_k, depth

    def search(self, query: str, k: int = 5) -> list[Hit]:
        fused: dict[str, float] = {}
        text: dict[str, str] = {}
        for r in self.retrievers:
            for rank, hit in enumerate(r.search(query, self.depth), start=1):
                fused[hit.tid] = fused.get(hit.tid, 0.0) + 1 / (self.rrf_k + rank)
                text.setdefault(hit.tid, hit.text)
        top = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [Hit(tid, score, text[tid]) for tid, score in top]
