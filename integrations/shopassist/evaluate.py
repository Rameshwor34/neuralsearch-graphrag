"""Measure ShopAssist retrieval before and after swapping ChromaDB.

Two things are compared on the same catalogue and the same queries:

1. **Chroma default** — its default embedding model (all-MiniLM-L6-v2) with an
   HNSW cosine index at the default `ef`. If ``chromadb`` is installed it is
   called for real; otherwise the same configuration is reproduced with
   sentence-transformers + hnswlib and clearly labelled "equivalent".
2. **NeuralSearch** — BM25, dense (bge-small) and hybrid (RRF), plus rerank when
   the cross-encoder is available.

Queries are customer-style phrasings derived from the catalogue (attribute
questions, category questions, budget questions). Relevant ids come from the
product the query was built from plus same-category alternatives, so the metric
is not a single-string lookup.

    python integrations/shopassist/evaluate.py --products 240
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "src", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from integrations.shopassist.adapter import NeuralSearchCollection, product_to_text  # noqa: E402

from neuralsearch.config import RESULTS_DIR, set_seed, write_json  # noqa: E402
from neuralsearch.eval.metrics import evaluate, latency_stats  # noqa: E402


def build_queries(
    products: list[dict],
) -> tuple[dict[str, str], dict[str, dict[str, int]]]:
    """Shopper-style queries with category-expanded relevance judgements."""
    by_category: dict[str, list[str]] = {}
    for product in products:
        by_category.setdefault(product["category"], []).append(product["id"])

    queries: dict[str, str] = {}
    qrels: dict[str, dict[str, int]] = {}
    for product in products[: len(products)]:
        qid = f"q-{product['id']}"
        price = product["price"]
        budget = int(price * 1.1)
        styles = [
            f"do you have {product['name'].lower()}",
            f"{product['category'].replace('_', ' ')} under {budget} dollars",
            f"{product['brand']} {product['category'].replace('_', ' ')} "
            f"with {product['description'].split('.')[0].lower()}",
        ]
        # deterministic pick: hash() varies between processes
        queries[qid] = styles[int(product["id"].split("-")[-1]) % len(styles)]
        relevant = {product["id"]: 2}
        for other in by_category[product["category"]][:6]:
            if other != product["id"]:
                relevant[other] = 1
        qrels[qid] = relevant
    return queries, qrels


class ChromaEquivalent:
    """all-MiniLM-L6-v2 + HNSW cosine: Chroma's default configuration."""

    name = "chroma-default-equivalent"

    def __init__(self, ids: list[str], documents: list[str], ef: int = 10) -> None:
        from sentence_transformers import SentenceTransformer

        from neuralsearch.dense.backends import HnswlibIndex

        self.ids = list(ids)
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        vectors = self.model.encode(
            documents,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self.index = HnswlibIndex(dim=vectors.shape[1], M=16, ef_construction=200, ef_search=ef)
        self.index.build(vectors)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        vector = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        ids, scores = self.index.search(vector, k=k)
        return [(self.ids[i], float(s)) for i, s in zip(ids, scores, strict=False)]

    def stats(self) -> dict:
        return {"backend": self.name, **self.index.stats()}


def run(
    retriever: object,
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    label: str,
    k: int = 10,
) -> dict:
    run_scores: dict[str, dict[str, float]] = {}
    latencies: list[float] = []
    for qid, text in queries.items():
        start = time.perf_counter()
        hits = retriever.search(text, k=100)
        latencies.append((time.perf_counter() - start) * 1000.0)
        run_scores[qid] = {doc: float(score) for doc, score in hits}
    metrics = evaluate(run_scores, qrels)
    return {"config": label, "metrics": metrics, "latency": latency_stats(latencies)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", type=int, default=240)
    parser.add_argument("--data", default=str(ROOT / "data" / "shopassist" / "products.json"))
    parser.add_argument("--skip-chroma", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    set_seed(42)
    path = Path(args.data)
    if not path.exists():
        from integrations.shopassist.make_catalog import build

        products = build(args.products)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(products, indent=2), encoding="utf-8")
        print(f"generated a sample catalogue with {len(products)} products at {path}")
    else:
        products = json.loads(path.read_text(encoding="utf-8"))

    ids = [p["id"] for p in products]
    documents = [product_to_text(p) for p in products]
    queries, qrels = build_queries(products)
    print(f"{len(products)} products, {len(queries)} queries")

    records = []
    if not args.skip_chroma:
        try:
            import chromadb  # type: ignore

            client = chromadb.EphemeralClient()
            collection = client.create_collection("products")
            collection.add(
                ids=ids,
                documents=documents,
                metadatas=[
                    {k: v for k, v in p.items() if isinstance(v, (str, int, float, bool))}
                    for p in products
                ],
            )

            class ChromaWrapper:
                name = "chroma-default"

                def search(self, query: str, k: int = 10):
                    result = collection.query(query_texts=[query], n_results=k)
                    return list(zip(result["ids"][0], [1.0] * len(result["ids"][0]), strict=False))

                def stats(self):
                    return {"backend": "chromadb", "vectors": collection.count()}

            records.append(run(ChromaWrapper(), queries, qrels, "chroma-default"))
        except Exception as exc:
            print(f"chromadb not usable ({exc}); using the documented equivalent")

    if not any(r["config"].startswith("chroma") for r in records):
        try:
            records.append(
                run(ChromaEquivalent(ids, documents), queries, qrels, "chroma-default-equivalent")
            )
        except Exception as exc:
            print(f"chroma-equivalent baseline skipped: {exc}")

    for mode, label in (
        ("bm25", "neuralsearch-bm25"),
        ("dense", "neuralsearch-dense"),
        ("hybrid", "neuralsearch-hybrid"),
    ):
        try:
            collection = NeuralSearchCollection(
                ids=ids, documents=documents, metadatas=products, mode=mode, device=args.device
            )
            records.append(run(collection.retriever, queries, qrels, label))
        except Exception as exc:
            print(f"{mode} skipped: {exc}")

    if any(r["config"] == "neuralsearch-hybrid" for r in records):
        try:
            from neuralsearch.rerank.cross_encoder import CrossEncoderReranker
            from neuralsearch.rerank.retriever import RerankRetriever

            collection = NeuralSearchCollection(
                ids=ids, documents=documents, mode="hybrid", device=args.device
            )
            reranked = RerankRetriever(
                collection.retriever,
                CrossEncoderReranker(device=args.device),
                texts=dict(zip(ids, documents, strict=False)),
                depth=30,
            )
            records.append(run(reranked, queries, qrels, "neuralsearch-hybrid-rerank"))
        except Exception as exc:
            print(f"rerank skipped: {exc}")

    best_before = next((r for r in records if r["config"].startswith("chroma")), None)
    best_after = max(
        (r for r in records if r["config"].startswith("neuralsearch")),
        key=lambda r: r["metrics"].get("nDCG@10", 0.0),
        default=None,
    )
    payload = {
        "catalogue": str(path),
        "products": len(products),
        "queries": len(queries),
        "records": records,
        "headline": {
            "before": best_before["config"] if best_before else None,
            "before_ndcg@10": best_before["metrics"].get("nDCG@10") if best_before else None,
            "after": best_after["config"] if best_after else None,
            "after_ndcg@10": best_after["metrics"].get("nDCG@10") if best_after else None,
            "before_p95_ms": best_before["latency"]["p95_ms"] if best_before else None,
            "after_p95_ms": best_after["latency"]["p95_ms"] if best_after else None,
        },
    }
    out = RESULTS_DIR / "shopassist" / "integration.json"
    write_json(out, payload)

    for record in records:
        metrics = record["metrics"]
        print(
            f"  {record['config']:<32} nDCG@10={metrics.get('nDCG@10', 0):.4f} "
            f"MRR@10={metrics.get('MRR@10', 0):.4f} p95={record['latency']['p95_ms']:.1f}ms"
        )
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
