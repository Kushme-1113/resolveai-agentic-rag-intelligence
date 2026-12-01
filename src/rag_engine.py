"""Hybrid RAG Engine: Chunking + Sentence-Transformer FAISS + BM25 + Citation Grounding."""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Tuple
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.config import KB_DIR, get_logger

logger = get_logger(__name__)
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class KBChunk:
    chunk_id: str
    doc_id: str
    title: str
    topic: str
    source_url: str
    text: str


def _parse_kb_file(path: Path) -> Tuple[Dict[str, str], str]:
    raw = path.read_text(encoding="utf-8")
    meta = {"doc_id": path.stem, "title": path.stem, "topic": "General", "source_url": ""}
    body = raw
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            for line in parts[1].strip().splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip()
            body = parts[2].strip()
    return meta, body


def chunk_text(text: str, chunk_size: int = 450, overlap: int = 80) -> List[str]:
    """Split text into overlapping character chunks aligned to word boundaries."""
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= chunk_size:
        return [clean] if clean else []
    chunks = []
    start = 0
    while start < len(clean):
        end = min(start + chunk_size, len(clean))
        if end < len(clean):
            sp = clean.rfind(" ", start, end)
            if sp > start + 100:
                end = sp
        chunks.append(clean[start:end].strip())
        if end >= len(clean):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class HybridRAGEngine:
    """FAISS dense retrieval + BM25 sparse retrieval + score fusion + grounding."""

    def __init__(
        self,
        kb_dir: Path = KB_DIR,
        chunk_size: int = 450,
        overlap: int = 80,
        embed_model_name: str = EMBED_MODEL_NAME,
    ) -> None:
        self.chunks: List[KBChunk] = []
        for md_path in sorted(kb_dir.glob("*.md")):
            meta, body = _parse_kb_file(md_path)
            for idx, ch in enumerate(chunk_text(body, chunk_size=chunk_size, overlap=overlap)):
                self.chunks.append(
                    KBChunk(
                        chunk_id=f"{meta['doc_id']}#C{idx+1}",
                        doc_id=meta["doc_id"],
                        title=meta["title"],
                        topic=meta["topic"],
                        source_url=meta["source_url"],
                        text=ch,
                    )
                )

        logger.info("Building FAISS + BM25 hybrid index over %d KB chunks...", len(self.chunks))
        self.embedder = SentenceTransformer(embed_model_name, device="cpu")
        texts = [f"{c.title} ({c.topic}): {c.text}" for c in self.chunks]
        embs = self.embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        self.index = faiss.IndexFlatIP(embs.shape[1])
        self.index.add(embs)

        self.bm25 = BM25Okapi([_tokenize(t) for t in texts])

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        dense_weight: float = 0.65,
        min_dense_threshold: float = 0.28,
    ) -> Tuple[List[Dict[str, object]], bool]:
        """Retrieve top_k chunks using hybrid FAISS + BM25 fusion.

        Returns (results_list, is_supported). If top dense similarity < min_dense_threshold,
        is_supported=False triggers safe unsupported-question refusal.
        """
        q_emb = self.embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        dense_scores, _ = self.index.search(q_emb, len(self.chunks))
        # Re-align dense scores by chunk position via full dot product or map
        # Since IndexFlatIP.search(k=N) returns sorted scores+ids, build full vector:
        dense_arr = np.zeros(len(self.chunks), dtype=np.float32)
        scores_all, ids_all = self.index.search(q_emb, len(self.chunks))
        for sc, idx in zip(scores_all[0], ids_all[0]):
            if idx >= 0:
                dense_arr[idx] = float(sc)

        max_dense = float(dense_arr.max()) if len(dense_arr) else 0.0
        bm25_arr = np.asarray(self.bm25.get_scores(_tokenize(query)), dtype=np.float32)

        d_norm = (dense_arr - dense_arr.min()) / (dense_arr.max() - dense_arr.min() + 1e-9)
        b_norm = (bm25_arr - bm25_arr.min()) / (bm25_arr.max() - bm25_arr.min() + 1e-9)
        hybrid = dense_weight * d_norm + (1.0 - dense_weight) * b_norm

        top_ids = np.argsort(-hybrid)[:top_k]
        results = []
        for idx in top_ids:
            ch = self.chunks[int(idx)]
            results.append(
                {
                    "chunk_id": ch.chunk_id,
                    "doc_id": ch.doc_id,
                    "title": ch.title,
                    "topic": ch.topic,
                    "source_url": ch.source_url,
                    "text": ch.text,
                    "dense_score": round(float(dense_arr[idx]), 4),
                    "bm25_score": round(float(bm25_arr[idx]), 4),
                    "hybrid_score": round(float(hybrid[idx]), 4),
                }
            )
        is_supported = max_dense >= min_dense_threshold
        return results, is_supported
