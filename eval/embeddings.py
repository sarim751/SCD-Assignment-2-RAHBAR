"""Embedding and similarity used by the offline evaluation and coverage check."""

import hashlib
import math

import httpx


def cosine(v1: list[float], v2: list[float]) -> float:
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    return dot / (n1 * n2) if n1 > 0 and n2 > 0 else 0.0


def embed_texts(texts: list[str], ollama_url: str, embed_model: str) -> list[list[float]]:
    def fallback(t: str, dim: int = 768) -> list[float]:
        h = hashlib.sha256(t.encode("utf-8")).digest()
        vals = [(b / 255.0) - 0.5 for b in h]
        vec = (vals * math.ceil(dim / len(vals)))[:dim]
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    url = f"{ollama_url.rstrip('/')}/api/embed"
    vectors: list[list[float]] = []
    batch_size = 16
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        ok = False
        try:
            with httpx.Client(timeout=30.0) as client:
                res = client.post(url, json={"model": embed_model, "input": batch})
                if res.status_code == 200:
                    embeds = res.json().get("embeddings") or []
                    if len(embeds) == len(batch):
                        vectors.extend(embeds)
                        ok = True
        except Exception:
            pass
        if not ok:
            dim = 768 if "nomic" in embed_model else 384
            vectors.extend(fallback(t, dim=dim) for t in batch)
    return vectors
