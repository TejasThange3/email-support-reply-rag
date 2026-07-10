"""Embed corpus emails and retrieve top-k similar past cases."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.llm_client import embed

DATA_DIR = ROOT / "data"
EMBEDDINGS_CACHE = ROOT / "corpus_embeddings.json"


def email_text(item: dict) -> str:
    ce = item["customer_email"]
    return f"Subject: {ce['subject']}\n\n{ce['body']}"


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


class Retriever:
    def __init__(self, corpus_path: Path | None = None, k: int = 3):
        self.k = k
        corpus_path = corpus_path or DATA_DIR / "corpus.json"
        with open(corpus_path, encoding="utf-8") as f:
            self.corpus = json.load(f)
        self._load_embeddings()

    def _load_embeddings(self):
        if EMBEDDINGS_CACHE.exists():
            with open(EMBEDDINGS_CACHE, encoding="utf-8") as f:
                cache = json.load(f)
            if len(cache) == len(self.corpus):
                self.embeddings = [np.array(v) for v in cache]
                print(f"Loaded {len(self.embeddings)} cached embeddings.")
                return

        print(f"Embedding {len(self.corpus)} corpus emails...")
        self.embeddings = []
        for i, item in enumerate(self.corpus):
            print(f"  [{i + 1}/{len(self.corpus)}] {item['id']}")
            vec = embed(email_text(item))
            self.embeddings.append(np.array(vec))

        with open(EMBEDDINGS_CACHE, "w", encoding="utf-8") as f:
            json.dump([v.tolist() for v in self.embeddings], f)

    def retrieve(self, query_item: dict) -> list[dict]:
        query_vec = np.array(embed(email_text(query_item)))
        scores = [
            (cosine_similarity(query_vec, emb), item)
            for emb, item in zip(self.embeddings, self.corpus)
        ]
        scores.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "id": item["id"],
                "category": item["category"],
                "customer_email": item["customer_email"],
                "sent_reply": item["sent_reply"],
                "similarity": round(sim, 4),
            }
            for sim, item in scores[: self.k]
        ]
