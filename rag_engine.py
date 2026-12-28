"""RAG core: embeddings, FAISS index, retrieval, prompting and LLM streaming."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import faiss
import numpy as np
import ollama
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
EMBED_MODEL_NAME = "intfloat/multilingual-e5-base"
DEFAULT_LLM = "qwen2.5:7b"
DATA_DIR = Path("data")
INDEX_FILE = "book.index"
CHUNKS_FILE = "chunks.json"
BATCH_SIZE = 32
LLM_CONTEXT_TOKENS = 4096  # Ollama's default (2048) truncates Persian context

SYSTEM_PROMPT = (
    "تو دستیار پرسش‌وپاسخ یک کتاب هستی و فقط بر اساس «متن کتاب» که در پیام کاربر می‌آید پاسخ می‌دهی.\n"
    "- اگر پاسخ در متن نبود، صادقانه بگو که اطلاعاتی در این باره در کتاب پیدا نکردی و چیزی از خودت نساز.\n"
    "- پاسخ را فقط به زبان فارسی، روان و منظم بنویس. اصطلاحات فنی را می‌توانی کنار معادل فارسی به انگلیسی بیاوری.\n"
    "- اگر پاسخ از چند بخش کتاب به دست می‌آید، آن‌ها را یکپارچه کن و تکرار نکن."
)


# ---------------------------------------------------------------------------
# Embedding model
# ---------------------------------------------------------------------------
def load_embedder() -> SentenceTransformer:
    """Load the embedding model from the local cache; download only if missing."""
    try:
        return SentenceTransformer(EMBED_MODEL_NAME, local_files_only=True)
    except Exception:
        return SentenceTransformer(EMBED_MODEL_NAME)


# ---------------------------------------------------------------------------
# Knowledge base (chunks + vector index)
# ---------------------------------------------------------------------------
@dataclass
class Hit:
    chunk: dict
    score: float  # cosine similarity, higher is better


@dataclass
class KnowledgeBase:
    source_name: str
    chunks: list[dict]
    index: faiss.Index

    @classmethod
    def build(
        cls,
        source_name: str,
        chunks: list[dict],
        embedder: SentenceTransformer,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> "KnowledgeBase":
        """Embed all chunks and build a cosine-similarity FAISS index."""
        if not chunks:
            raise ValueError("No text could be extracted from the PDF.")

        # e5 models expect the "passage: " prefix for documents
        texts = [f"passage: {c['text']}" for c in chunks]
        batches = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start:start + BATCH_SIZE]
            batches.append(embedder.encode(batch, normalize_embeddings=True, show_progress_bar=False))
            if on_progress:
                on_progress(min(start + BATCH_SIZE, len(texts)), len(texts))

        matrix = np.vstack(batches).astype("float32")
        # Vectors are L2-normalised, so inner product == cosine similarity
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        return cls(source_name, chunks, index)

    def search(self, question: str, embedder: SentenceTransformer, top_k: int = 4) -> list[Hit]:
        """Return the `top_k` chunks most similar to the question."""
        vec = embedder.encode([f"query: {question}"], normalize_embeddings=True).astype("float32")
        scores, ids = self.index.search(vec, min(top_k, self.index.ntotal))
        return [Hit(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]

    # -- persistence --------------------------------------------------------
    def save(self, directory: Path = DATA_DIR) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / INDEX_FILE))
        payload = {"source_name": self.source_name, "chunks": self.chunks}
        (directory / CHUNKS_FILE).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path = DATA_DIR) -> "KnowledgeBase | None":
        """Load a previously saved knowledge base, or None if unavailable."""
        index_path, chunks_path = directory / INDEX_FILE, directory / CHUNKS_FILE
        if not (index_path.exists() and chunks_path.exists()):
            return None
        try:
            payload = json.loads(chunks_path.read_text(encoding="utf-8"))
            index = faiss.read_index(str(index_path))
            return cls(payload["source_name"], payload["chunks"], index)
        except Exception:
            return None

    @staticmethod
    def delete(directory: Path = DATA_DIR) -> None:
        shutil.rmtree(directory, ignore_errors=True)


# ---------------------------------------------------------------------------
# LLM (Ollama)
# ---------------------------------------------------------------------------
def list_local_models() -> list[str]:
    """Names of the models installed in Ollama (empty list if unreachable)."""
    try:
        response = ollama.list()
        names = []
        for model in response["models"]:
            try:
                names.append(model["model"])
            except (KeyError, TypeError):
                names.append(model["name"])  # older ollama-python versions
        return names
    except Exception:
        return []


def build_user_prompt(question: str, hits: list[Hit]) -> str:
    context = "\n\n".join(f"[منبع {i}]\n{h.chunk['text']}" for i, h in enumerate(hits, 1))
    return f"متن کتاب:\n{context}\n\nسوال کاربر:\n{question}"


def stream_answer(model: str, question: str, hits: list[Hit]) -> Iterator[str]:
    """Yield the answer token by token."""
    stream = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, hits)},
        ],
        stream=True,
        options={"temperature": 0.2, "num_ctx": LLM_CONTEXT_TOKENS},
    )
    for part in stream:
        token = part["message"]["content"]
        if token:
            yield token
