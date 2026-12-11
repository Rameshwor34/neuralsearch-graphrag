"""Download the encoder and reranker weights so benchmarks run offline later."""

from __future__ import annotations

import sys
import time


def fetch(kind: str, name: str) -> None:
    start = time.time()
    if kind == "encoder":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(name, device="cpu")
        model.encode(["warm up"], show_progress_bar=False)
    else:
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(name, device="cpu")
        model.predict([("warm up query", "warm up passage")])
    print(f"{kind} {name} ready in {time.time() - start:.1f}s")


if __name__ == "__main__":
    fetch("encoder", sys.argv[1] if len(sys.argv) > 1 else "BAAI/bge-small-en-v1.5")
    fetch("reranker", "cross-encoder/ms-marco-MiniLM-L-6-v2")
