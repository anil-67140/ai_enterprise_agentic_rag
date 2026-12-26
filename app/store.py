"""Hybrid search: dense vectors + BM25-style sparse vectors, fused with RRF, then reranked."""
import atexit
import hashlib
import re
import uuid
from collections import Counter
from functools import lru_cache

from qdrant_client import QdrantClient, models

from app.config import settings

NAME = "docs"


@lru_cache
def client() -> QdrantClient:
    db = QdrantClient(path=f"{settings.storage}/qdrant")  # embedded, no server
    atexit.register(db.close)
    return db


@lru_cache
def embedder():
    from fastembed import TextEmbedding

    return TextEmbedding(settings.embed_model)


@lru_cache
def reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(settings.rerank_model)


def sparse(text: str, is_query: bool = False) -> models.SparseVector:
    """Term-frequency vector with saturation; Qdrant applies IDF at query time."""
    counts = Counter(
        int(hashlib.md5(w.encode()).hexdigest()[:7], 16) for w in re.findall(r"[a-z0-9]+", text.lower())
    )
    values = [1.0 if is_query else c * 2.2 / (c + 1.2) for c in counts.values()]
    return models.SparseVector(indices=list(counts), values=values)


def build(chunks: list[dict]) -> None:
    db = client()
    if db.collection_exists(NAME):
        db.delete_collection(NAME)
    use_dense = settings.search_mode != "bm25"
    dense = list(embedder().embed([c["text"] for c in chunks])) if use_dense else []
    db.create_collection(
        NAME,
        vectors_config={"dense": models.VectorParams(size=len(dense[0]), distance=models.Distance.COSINE)}
        if use_dense else {},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    points = []
    for i, c in enumerate(chunks):
        vector = {"bm25": sparse(c["text"])}
        if use_dense:
            vector["dense"] = dense[i].tolist()
        points.append(models.PointStruct(id=str(uuid.uuid4()), vector=vector, payload=c))
    db.upsert(NAME, points)


def search(query: str, k: int = 4, mode: str | None = None) -> list[dict]:
    mode = mode or settings.search_mode
    db = client()
    keyword = sparse(query, is_query=True)
    if mode == "bm25":
        found = db.query_points(NAME, query=keyword, using="bm25", limit=k)
    else:
        vector = next(iter(embedder().query_embed(query))).tolist()
        if mode == "dense":
            found = db.query_points(NAME, query=vector, using="dense", limit=k)
        else:
            found = db.query_points(
                NAME,
                prefetch=[
                    models.Prefetch(query=vector, using="dense", limit=20),
                    models.Prefetch(query=keyword, using="bm25", limit=20),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=20 if mode == "rerank" else k,
            )
    docs = [dict(p.payload) for p in found.points]
    if mode == "rerank" and docs:
        scores = reranker().rerank(query, [d["text"] for d in docs])
        ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
        docs = [d for s, d in ranked if s >= settings.min_rerank_score][:k]
    return docs
