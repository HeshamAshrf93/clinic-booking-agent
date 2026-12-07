"""Retrieval for the FAQ agent: the clinic's knowledge base in Qdrant.

- Source of truth: markdown files in knowledge/. Each "## " section is one chunk.
- Embeddings: Gemini (`gemini-embedding-001`, multilingual) in production, or a local hashing
  embedder that needs no API (tests, offline runs).
- Store: Qdrant. A server when QDRANT_URL is set (docker compose), otherwise Qdrant's embedded
  mode on disk (QDRANT_PATH) — same API, no extra service.
- The collection name carries a hash of the content and the embedder, so editing a knowledge
  file (or switching embedder) rebuilds the index automatically on the next start.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Chunk:
    id: int
    heading: str
    text: str
    source: str


@dataclass(frozen=True)
class Hit:
    heading: str
    text: str
    source: str
    score: float


# ---- text helpers ------------------------------------------------------------

_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ]")
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def normalize(text: str) -> str:
    """Lower-case, strip Arabic diacritics/tatweel, unify alef/yaa/taa marbuta and digits."""
    t = _DIACRITICS.sub("", text.lower()).translate(_ARABIC_DIGITS)
    t = re.sub("[إأآٱ]", "ا", t)
    t = t.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    return re.sub(r"\s+", " ", t).strip()


def chunk_markdown(text: str, source: str, start_id: int = 0) -> list[Chunk]:
    """One chunk per '## ' section; text before the first section (the file's notes) is skipped."""
    chunks: list[Chunk] = []
    for part in re.split(r"(?m)^## ", text)[1:]:
        heading, _, body = part.partition("\n")
        body = body.strip()
        if body:
            chunks.append(Chunk(start_id + len(chunks), heading.strip(), f"{heading.strip()}\n{body}", source))
    return chunks


def load_chunks(kb_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(kb_dir.glob("*.md")):
        chunks += chunk_markdown(path.read_text(encoding="utf-8"), path.name, start_id=len(chunks))
    return chunks


# ---- embedders ---------------------------------------------------------------

class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str], kind: str) -> list[list[float]]:
        """kind is "document" (indexing) or "query" (searching)."""
        ...


_STOPWORDS = set(normalize(
    "في من على عن الى إلى لو مع و او أو ده دي دا ايه إيه هل ممكن انا أنا انت إنت عندكم عندك بتاع "
    "the a an is are do does to of for in on at and or i you we can my your what how is it with"
).split())


def _features(text: str) -> list[str]:
    """Whole words plus their character 3-grams (3-grams survive Arabic prefixes like ال/ب/و)."""
    feats: list[str] = []
    for word in normalize(re.sub(r"[^\w\s]", " ", text)).split():
        if word in _STOPWORDS:
            continue
        feats.append("w:" + word)
        w = f" {word} "
        feats += ["g:" + w[i:i + 3] for i in range(len(w) - 2)]
    return feats


class HashingEmbedder:
    """Local, deterministic embedder: hashed words + character 3-grams, weighted by IDF.

    No API calls, so tests and offline demos work. Much weaker than Gemini embeddings, which is
    why the FAQ agent also checks every answer against the retrieved text (NO_ANSWER rule).
    """

    def __init__(self, dim: int = 2048) -> None:
        self.dim = dim
        self.name = f"hash{dim}"
        self._idf: dict[str, float] = {}

    def fit(self, documents: list[str]) -> None:
        """Learn which features are rare (informative) in this knowledge base."""
        df: dict[str, int] = {}
        for doc in documents:
            for f in set(_features(doc)):
                df[f] = df.get(f, 0) + 1
        n = len(documents)
        self._idf = {f: math.log((n + 1) / (c + 1)) + 1.0 for f, c in df.items()}
        self.name = f"hash{self.dim}-" + hashlib.sha256("".join(sorted(documents)).encode()).hexdigest()[:6]

    def embed(self, texts: list[str], kind: str) -> list[list[float]]:
        default_idf = math.log(len(self._idf) + 2) if self._idf else 1.0  # unseen features: rare
        out = []
        for text in texts:
            v = [0.0] * self.dim
            for f in _features(text):
                h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=4).digest(), "little")
                weight = (2.0 if f.startswith("w:") else 1.0) * self._idf.get(f, default_idf if kind == "document" else 0.0)
                v[h % self.dim] += weight
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


class GeminiEmbedder:
    def __init__(self, api_key: str, model: str = "gemini-embedding-001", dim: int = 768) -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self.model, self.dim = model, dim
        self.name = f"{model}-{dim}"

    def embed(self, texts: list[str], kind: str) -> list[list[float]]:
        from google.genai import types

        task = "RETRIEVAL_DOCUMENT" if kind == "document" else "RETRIEVAL_QUERY"
        out: list[list[float]] = []
        for i in range(0, len(texts), 50):  # stay under the batch limit
            res = self._client.models.embed_content(
                model=self.model,
                contents=texts[i:i + 50],
                config=types.EmbedContentConfig(task_type=task, output_dimensionality=self.dim),
            )
            for e in res.embeddings:  # truncated Gemini vectors need re-normalising for cosine
                n = math.sqrt(sum(x * x for x in e.values)) or 1.0
                out.append([x / n for x in e.values])
        return out


# ---- knowledge base ----------------------------------------------------------

class KnowledgeBase:
    def __init__(self, client, embedder: Embedder, chunks: list[Chunk], min_score: float) -> None:
        from qdrant_client import models

        self.client, self.embedder, self.min_score = client, embedder, min_score
        if hasattr(embedder, "fit"):
            embedder.fit([c.text for c in chunks])
        digest = hashlib.sha256(
            (embedder.name + "".join(c.text for c in chunks)).encode("utf-8")
        ).hexdigest()[:10]
        self.collection = f"clinic_kb_{digest}"
        if not client.collection_exists(self.collection):
            log.info("indexing %d knowledge chunks into %s", len(chunks), self.collection)
            client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(size=embedder.dim, distance=models.Distance.COSINE),
            )
            if chunks:
                vectors = embedder.embed([c.text for c in chunks], "document")
                client.upsert(
                    self.collection,
                    points=[
                        models.PointStruct(id=c.id, vector=v, payload={"heading": c.heading, "text": c.text, "source": c.source})
                        for c, v in zip(chunks, vectors)
                    ],
                )
            for old in client.get_collections().collections:  # drop stale versions
                if old.name.startswith("clinic_kb_") and old.name != self.collection:
                    client.delete_collection(old.name)

    def search(self, query: str, k: int = 3) -> list[Hit]:
        vector = self.embedder.embed([query], "query")[0]
        res = self.client.query_points(self.collection, query=vector, limit=k, score_threshold=self.min_score)
        return [Hit(p.payload["heading"], p.payload["text"], p.payload["source"], float(p.score)) for p in res.points]


def open_knowledge_base(settings, client=None, embedder: Embedder | None = None) -> KnowledgeBase | None:
    """Build or reuse the index for knowledge/*.md. Returns None (FAQ disabled) if there is nothing to index."""
    kb_dir = Path(settings.kb_dir)
    if not kb_dir.is_absolute():
        kb_dir = ROOT / kb_dir
    chunks = load_chunks(kb_dir) if kb_dir.is_dir() else []
    if not chunks:
        log.warning("no knowledge files in %s; FAQ questions go to the booking agent", kb_dir)
        return None

    if embedder is None:
        if settings.embeddings == "gemini" and settings.gemini_api_key:
            embedder = GeminiEmbedder(settings.gemini_api_key, settings.embedding_model)
        else:
            embedder = HashingEmbedder()
    min_score = settings.rag_min_score if settings.rag_min_score >= 0 else (
        0.55 if isinstance(embedder, GeminiEmbedder) else 0.05
    )
    if client is None:
        from qdrant_client import QdrantClient

        client = QdrantClient(url=settings.qdrant_url) if settings.qdrant_url else QdrantClient(path=settings.qdrant_path)
    return KnowledgeBase(client, embedder, chunks, min_score)
