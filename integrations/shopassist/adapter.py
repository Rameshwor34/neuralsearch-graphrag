"""A drop-in replacement for a ChromaDB collection in ShopAssist AI.

ShopAssist AI queries a Chroma collection like this:

```python
results = collection.query(query_texts=[message], n_results=5)
docs = results["documents"][0]
```

``NeuralSearchCollection`` implements that call shape over our hybrid stack
(BM25 + bge-small + RRF), so swapping the retriever is a one-line change in the
agent code:

```python
# before
collection = chroma_client.get_or_create_collection("products")
# after
from integrations.shopassist.adapter import NeuralSearchCollection
collection = NeuralSearchCollection.from_json("data/products.json")
```

Only the read path is replaced. Writes are not supported on purpose: the
catalogue is rebuilt when it changes, which keeps the index honest.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

DEFAULT_TEXT_TEMPLATE = "{name}. {category}. {description} Price {price}. Stock {stock}."


def product_to_text(product: Mapping[str, Any], template: str = DEFAULT_TEXT_TEMPLATE) -> str:
    """Flatten a product record into the text that gets indexed."""
    fields = {
        "name": product.get("name") or product.get("title") or "",
        "category": product.get("category", ""),
        "description": product.get("description", ""),
        "price": product.get("price", ""),
        "stock": product.get("stock", product.get("in_stock", "")),
        "brand": product.get("brand", ""),
    }
    try:
        return template.format(**fields).strip()
    except KeyError:
        return " ".join(str(value) for value in fields.values()).strip()


class NeuralSearchCollection:
    """Chroma-compatible ``query`` over the NeuralSearch hybrid retriever."""

    def __init__(
        self,
        ids: Sequence[str],
        documents: Sequence[str],
        metadatas: Sequence[Mapping[str, Any]] | None = None,
        mode: str = "hybrid",
        model: str = "bge-small-en-v1.5",
        device: str = "auto",
        bm25_k1: float = 0.9,
        bm25_b: float = 0.4,
        k_rrf: int = 60,
        index_kind: str = "hnswlib",
    ) -> None:
        from neuralsearch.bench.pipeline import BenchmarkRunner  # noqa: F401  (import check)
        from neuralsearch.dense.encoder import Encoder
        from neuralsearch.dense.retriever import DenseRetriever
        from neuralsearch.hybrid.retriever import HybridRetriever
        from neuralsearch.lexical.bm25 import BM25Config
        from neuralsearch.lexical.retriever import BM25Retriever

        self.ids = list(ids)
        self.documents = list(documents)
        self.metadatas = list(metadatas or [{} for _ in self.ids])
        self.mode = mode

        bm25 = BM25Retriever(self.ids, self.documents, BM25Config(k1=bm25_k1, b=bm25_b))
        if mode == "bm25":
            self.retriever = bm25
        else:
            encoder = Encoder(model=model, device=device)
            dense = DenseRetriever(
                encoder=encoder,
                corpus_ids=self.ids,
                vectors=encoder.encode_passages(self.documents),
                index_kind=index_kind,
            )
            self.retriever = (
                dense if mode == "dense" else HybridRetriever([bm25, dense], k_rrf=k_rrf)
            )

    # ---------------------------------------------------------------- builders
    @classmethod
    def from_json(
        cls, path: str | Path, text_field: str | None = None, **kwargs: Any
    ) -> NeuralSearchCollection:
        """Build from a JSON list of products (or a ``{"products": [...]}`` object)."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        products: Iterable[Mapping[str, Any]] = (
            payload["products"] if isinstance(payload, dict) and "products" in payload else payload
        )
        products = list(products)
        ids = [str(p.get("id") or p.get("sku") or index) for index, p in enumerate(products)]
        documents = [
            p[text_field] if text_field and text_field in p else product_to_text(p)
            for p in products
        ]
        return cls(ids=ids, documents=documents, metadatas=products, **kwargs)

    # ------------------------------------------------------------------- query
    def query(
        self,
        query_texts: Sequence[str],
        n_results: int = 5,
        where: Mapping[str, Any] | None = None,
        **_ignored: Any,
    ) -> dict[str, list[list[Any]]]:
        """Chroma-shaped response: documents, metadatas, ids and distances."""
        all_docs: list[list[str]] = []
        all_meta: list[list[Mapping[str, Any]]] = []
        all_ids: list[list[str]] = []
        all_dist: list[list[float]] = []

        for text in query_texts:
            hits = self.retriever.search(text, k=max(n_results * 4, n_results))
            chosen: list[tuple[int, float]] = []
            for doc_id, score in hits:
                index = self.ids.index(doc_id)
                if where and not _matches(self.metadatas[index], where):
                    continue
                chosen.append((index, score))
                if len(chosen) >= n_results:
                    break
            all_docs.append([self.documents[i] for i, _ in chosen])
            all_meta.append([self.metadatas[i] for i, _ in chosen])
            all_ids.append([self.ids[i] for i, _ in chosen])
            all_dist.append(
                [round(1.0 - float(score), 6) if score <= 1.0 else 0.0 for _, score in chosen]
            )

        return {
            "documents": all_docs,
            "metadatas": all_meta,
            "ids": all_ids,
            "distances": all_dist,
        }

    def count(self) -> int:
        return len(self.ids)


def _matches(metadata: Mapping[str, Any], where: Mapping[str, Any]) -> bool:
    """Support the small ``where`` subset ShopAssist uses (equality filters)."""
    for key, expected in where.items():
        if isinstance(expected, Mapping) and "$eq" in expected:
            expected = expected["$eq"]
        if metadata.get(key) != expected:
            return False
    return True
