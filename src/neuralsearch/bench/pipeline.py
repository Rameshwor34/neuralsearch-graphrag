"""Build every retriever for one dataset and record what it scores.

One ``BenchmarkRunner`` per dataset keeps the expensive objects (corpus, BM25
index, encoder, embeddings, reranker, graph) alive across the whole ablation, so
each additional configuration costs only its own retrieval pass.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from neuralsearch.config import DEFAULT_SEED, RESULTS_DIR, set_seed
from neuralsearch.data.beir import BEIRDataset, load_beir
from neuralsearch.dense.colbert import ColBERTEncoder, ColBERTRetriever
from neuralsearch.dense.encoder import Encoder
from neuralsearch.dense.retriever import DenseRetriever
from neuralsearch.eval.answers import answer_recall
from neuralsearch.hybrid.retriever import HybridRetriever
from neuralsearch.lexical.bm25 import BM25Config
from neuralsearch.lexical.retriever import BM25Retriever
from neuralsearch.lexical.splade import (
    DEFAULT_SPLADE_MAX_LENGTH,
    DEFAULT_SPLADE_MODEL,
    SpladeEncoder,
    SpladeRetriever,
)
from neuralsearch.lexical.tokenizer import TokenizerName
from neuralsearch.retrieval import Retriever, RunOutcome, evaluate_retriever, save_record

logger = logging.getLogger(__name__)

DEFAULT_ENCODER = "bge-small-en-v1.5"
DEFAULT_COLBERT_MODEL = "bge-small-en-v1.5"


class BenchmarkRunner:
    """Holds the dataset and the lazy caches used by all configurations."""

    def __init__(
        self,
        dataset: str | BEIRDataset,
        model: str = DEFAULT_ENCODER,
        device: str = "auto",
        limit_queries: int | None = None,
        max_docs: int | None = None,
        seed: int = DEFAULT_SEED,
        out_dir: Path | None = None,
        data_dir: Path | None = None,
        graph_extractor: str = "blank",
        graph_model: str = "en_core_web_sm",
        tokenizer: TokenizerName = "unicode",
        rerank_model: str | None = None,
        rerank_int8: bool = False,
    ) -> None:
        set_seed(seed)
        self.seed = seed
        # A name loads a BEIR benchmark; a loaded dataset (for example a
        # customer corpus from ``neuralsearch.data.corpus.load_documents``) is
        # used as is, with its fingerprinted name keying every cache.
        if isinstance(dataset, BEIRDataset):
            self.dataset = dataset
        else:
            self.dataset = load_beir(dataset, data_dir=data_dir)
        self.name = self.dataset.name
        self.model = model
        self.device = device
        self.out_dir = Path(out_dir or RESULTS_DIR)
        self.max_docs = max_docs
        self.graph_extractor = graph_extractor
        self.graph_model = graph_model
        self.tokenizer: TokenizerName = tokenizer
        self.rerank_model = rerank_model
        self.rerank_int8 = rerank_int8

        self.doc_ids, self.doc_texts = self.dataset.corpus_texts()
        if max_docs is not None:
            self.doc_ids = self.doc_ids[:max_docs]
            self.doc_texts = self.doc_texts[:max_docs]
        self.text_by_id = dict(zip(self.doc_ids, self.doc_texts, strict=False))

        self.query_ids = [qid for qid in self.dataset.queries if qid in self.dataset.qrels]
        if limit_queries is not None:
            self.query_ids = self.query_ids[:limit_queries]
        self.qrels = {qid: self.dataset.qrels[qid] for qid in self.query_ids}

        self._bm25: BM25Retriever | None = None
        self._encoder: Encoder | None = None
        self._vectors: np.ndarray | None = None
        self._splade_encoders: dict[tuple[str, int], SpladeEncoder] = {}
        self._splade_matrices: dict[tuple[str, str, int], tuple[Any, float]] = {}
        self._colbert_encoders: dict[str, ColBERTEncoder] = {}
        self._colbert_matrices: dict[tuple[str, str], tuple[list[np.ndarray], float]] = {}
        self._reranker: Any = None
        self._graphs: dict[tuple[str, str, bool], Any] = {}
        self.records: list[dict[str, Any]] = []
        self.build_log: list[dict[str, Any]] = []

    # ---------------------------------------------------------------- builders
    def bm25(self, k1: float = 0.9, b: float = 0.4, label: str = "bm25") -> BM25Retriever:
        config = BM25Config(k1=k1, b=b, tokenizer=self.tokenizer)
        if self._bm25 is None or self._bm25.config != config:
            self._bm25 = BM25Retriever(self.doc_ids, self.doc_texts, config, label=label)
            self._bm25.name = label
            self.build_log.append({"config": label, "build_time_s": self._bm25.build_time_s})
        return self._bm25

    def encoder(self) -> Encoder:
        if self._encoder is None:
            self._encoder = Encoder(model=self.model, device=self.device)
        return self._encoder

    def vectors(self, force: bool = False) -> np.ndarray:
        if self._vectors is None or force:
            suffix = f"{self.name}-{self.max_docs}" if self.max_docs else self.name
            self._vectors = self.encoder().encode_corpus_cached(
                suffix, self.doc_texts, expected_count=len(self.doc_texts), force=force
            )
        return self._vectors

    def dense(
        self, index_kind: str = "flat", label: str | None = None, **kwargs: Any
    ) -> DenseRetriever:
        vectors = self.vectors()
        return DenseRetriever(
            encoder=self.encoder(),
            corpus_ids=self.doc_ids,
            vectors=vectors,
            index_kind=index_kind,
            label=label or f"dense-{self.encoder().name}-{index_kind}",
            **kwargs,
        )

    def hybrid(
        self,
        k_rrf: int = 60,
        fusion: str = "rrf",
        label: str = "hybrid-rrf",
        depths: Sequence[int] | None = None,
        weights: Sequence[float] | None = None,
        parts: Sequence[Retriever] | None = None,
        parallel: bool = False,
    ) -> HybridRetriever:
        """Fuse BM25 and dense search.

        ``parts`` passes the retrievers to fuse; by default a BM25 and a flat
        dense retriever are built. The API passes the ones it already serves,
        so the hybrid mode shares their index (and sees documents added later).
        """
        if label == "hybrid-rrf" and self.model != DEFAULT_ENCODER:
            # Records are saved by config name; keep each encoder's hybrid row.
            label = f"hybrid-rrf-{self.model}"
        return HybridRetriever(
            list(parts) if parts is not None else [self.bm25(), self.dense("flat")],
            k_rrf=k_rrf,
            depths=depths,
            weights=weights,
            fusion=fusion,
            label=label,
            parallel=parallel,
        )

    def splade(
        self,
        model: str = DEFAULT_SPLADE_MODEL,
        label: str = "splade",
        max_length: int = DEFAULT_SPLADE_MAX_LENGTH,
        threads: int | None = None,
    ) -> SpladeRetriever:
        """SPLADE-style sparse retrieval; the corpus matrix is cached per model."""
        encoder_key = (model, max_length)
        if encoder_key not in self._splade_encoders:
            self._splade_encoders[encoder_key] = SpladeEncoder(
                model=model,
                device=self.device,
                max_length=max_length,
                threads=threads,
                show_progress=True,
            )
        encoder = self._splade_encoders[encoder_key]
        suffix = f"{self.name}-{self.max_docs}" if self.max_docs else self.name
        key = (model, suffix, max_length)
        if key not in self._splade_matrices:
            matrix = encoder.encode_corpus_cached(
                suffix, self.doc_texts, expected_count=len(self.doc_texts)
            )
            build = encoder.last_build_time_s
            self._splade_matrices[key] = (matrix, build)
            self.build_log.append({"config": f"splade-{encoder.short_name}", "build_time_s": build})
        matrix, build = self._splade_matrices[key]
        return SpladeRetriever(encoder, self.doc_ids, matrix, label=label, build_time_s=build)

    def colbert(
        self,
        model: str = DEFAULT_COLBERT_MODEL,
        label: str = "colbert",
    ) -> ColBERTRetriever:
        """Late-interaction retrieval over cached per-passage token embeddings.

        MaxSim scores each query against every passage; the token-embedding
        matrix is cached on disk like the dense vectors, so a restart reuses it.
        """
        encoder_key = model
        if encoder_key not in self._colbert_encoders:
            self._colbert_encoders[encoder_key] = ColBERTEncoder(
                model=model,
                device=self.device,
                show_progress=True,
            )
        encoder = self._colbert_encoders[encoder_key]
        suffix = f"{self.name}-{self.max_docs}" if self.max_docs else self.name
        dict_key = (model, suffix)
        if dict_key not in self._colbert_matrices:
            passages = encoder.encode_corpus_cached(
                suffix, self.doc_texts, expected_count=len(self.doc_texts)
            )
            build = 0.0  # token-encoding time is not tracked per-passage here
            self._colbert_matrices[dict_key] = (passages, build)
            self.build_log.append({"config": f"colbert-{encoder.name}", "build_time_s": build})
        passages, build = self._colbert_matrices[dict_key]
        return ColBERTRetriever(
            encoder, self.doc_ids, passages, label=label
        )

    def reranker(self) -> Any:
        if self._reranker is None:
            from neuralsearch.rerank.cross_encoder import CrossEncoderReranker

            options: dict[str, Any] = {"device": self.device, "quantize": self.rerank_int8}
            if self.rerank_model:
                options["model"] = self.rerank_model
            self._reranker = CrossEncoderReranker(**options)
        return self._reranker

    def rerank(self, base: Retriever, depth: int = 50, label: str = "hybrid-rrf-rerank") -> Any:
        from neuralsearch.rerank.retriever import RerankRetriever

        return RerankRetriever(
            base=base,
            reranker=self.reranker(),
            texts=self.text_by_id,
            depth=depth,
            label=label,
        )

    def graph(
        self,
        base: Retriever,
        hops: int = 2,
        label: str = "graph-hybrid-ppr",
        extractor: str | None = None,
        model: str | None = None,
        title_links: bool = False,
    ) -> Any:
        """Graph retrieval over a cached entity-passage graph.

        ``extractor`` selects the entity backend (``auto``, ``spacy``, ``blank``
        or ``regex``) and defaults to the runner's setting, which is ``blank``
        so recorded graph numbers reproduce whether or not ``en_core_web_sm`` is
        installed. The cache file is keyed by the resolved backend and model, so
        switching extractors never silently reuses another graph.

        ``title_links`` links every passage to the entity that names it (its
        title), so mentions of an article's subject lead to that article.
        """
        from neuralsearch.config import CACHE_DIR
        from neuralsearch.graph.build import (
            GraphCacheError,
            build_graph,
            load_graph,
            save_graph,
        )
        from neuralsearch.graph.entities import EntityExtractor
        from neuralsearch.graph.retriever import GraphRetriever

        preferred = extractor or self.graph_extractor
        model_name = model or self.graph_model
        candidate = EntityExtractor(backend=preferred, model=model_name)
        loaded = candidate.loaded_backend
        key = (loaded, model_name, title_links)
        if key not in self._graphs:
            safe_model = "".join(c if c.isalnum() or c in "-_" else "_" for c in model_name)
            suffix = "-titles" if title_links else ""
            cache_name = f"{self.name}-{len(self.doc_ids)}-{loaded}-{safe_model}{suffix}.json.gz"
            cache = CACHE_DIR / "graphs" / cache_name
            graph_obj = None
            if cache.exists():
                try:
                    graph_obj = load_graph(str(cache))
                except GraphCacheError as exc:
                    logger.warning("rebuilding the graph: %s", exc)
            if graph_obj is None:
                titles = None
                if title_links:
                    titles = {
                        doc_id: self.dataset.corpus[doc_id].get("title", "")
                        for doc_id in self.doc_ids
                    }
                graph_obj = build_graph(
                    self.text_by_id, extractor=candidate, progress=True, titles=titles
                )
                try:
                    save_graph(graph_obj, str(cache))
                except OSError:  # pragma: no cover - cache is best effort
                    pass
            self._graphs[key] = graph_obj
            self.build_log.append(
                {"config": f"graph-{loaded}{suffix}", "build_time_s": graph_obj.build_time_s}
            )
        return GraphRetriever(self._graphs[key], base=base, hops=hops, label=label)

    # ------------------------------------------------------------------- runs
    def run(
        self,
        retriever: Retriever,
        config: str | None = None,
        notes: str = "",
        progress: bool = True,
    ) -> dict[str, Any]:
        """Evaluate one retriever on the runner's query subset and save the record."""
        outcome: RunOutcome = evaluate_retriever(
            retriever,
            _QueryView(self.dataset, self.query_ids),
            config=config,
            top_k=100,
            progress=progress,
        )
        record = outcome.record(self.qrels, seed=self.seed, notes=notes)
        if self.dataset.answers:
            self._add_answer_recall(record, outcome.run)
        record["documents"] = len(self.doc_ids)
        record["query_count"] = len(self.query_ids)
        record["encoder"] = self.model
        path = save_record(record, self.out_dir)
        record["_path"] = str(path)
        self.records.append(record)
        metrics = record["metrics"]
        print(
            f"  [{record['config']:<32}] nDCG@10={metrics.get('nDCG@10', 0):.4f} "
            f"R@2={metrics.get('Recall@2', 0):.4f} R@5={metrics.get('Recall@5', 0):.4f} "
            f"R@100={metrics.get('Recall@100', 0):.4f} p95={record['latency']['p95_ms']:.1f}ms"
        )
        return record

    def _add_answer_recall(
        self, record: dict[str, Any], run: dict[str, dict[str, float]], ks: Sequence[int] = (5, 10)
    ) -> None:
        """Share of questions whose reference answer occurs in the top-k passages."""
        answers = self.dataset.answers
        qids = sorted(qid for qid in run if qid in answers)
        if not qids:
            return
        per_query: dict[str, list[float]] = {f"AnswerRecall@{k}": [] for k in ks}
        for qid in qids:
            ranked = sorted(run[qid].items(), key=lambda item: -item[1])
            texts = [self.text_by_id.get(doc_id, "") for doc_id, _ in ranked[: max(ks)]]
            for k in ks:
                per_query[f"AnswerRecall@{k}"].append(answer_recall(answers[qid], texts, k))
        for name, values in per_query.items():
            record["metrics"][name] = round(sum(values) / len(values), 6)
        record["answer_recall_qids"] = qids
        record["answer_recall_per_query"] = per_query

    # ---------------------------------------------------------------- sweeps
    def hnsw_sweep(
        self,
        efs: Sequence[int] = (10, 20, 40, 80, 160, 320),
        backends: Sequence[str] = ("own-hnsw", "hnswlib", "faiss-hnsw"),
        n_queries: int = 100,
        k: int = 10,
        M: int = 32,
        ef_construction: int = 200,
        reruns: int = 2,
    ) -> dict[str, Any]:
        """Recall@k against exact search versus queries per second, per backend.

        Exact (flat) results are the ground truth. Every backend is measured on
        the same query sample, with the best of ``reruns`` timed passes to reduce
        scheduler noise.
        """
        from neuralsearch.dense.backends import make_index

        vectors = self.vectors()
        qids = self.query_ids[:n_queries]
        queries = self.encoder().encode_queries([self.dataset.queries[q] for q in qids])
        sample = int(vectors.shape[0])

        exact = make_index("flat", dim=vectors.shape[1]).build(vectors)
        truth: list[set[int]] = [set(exact.search(query, k=k)[0]) for query in queries]

        results: list[dict[str, Any]] = []
        for backend in backends:
            try:
                variants = [backend]
                if backend == "own-hnsw":
                    from neuralsearch.hnsw.selector import available_backends

                    variants = [f"own-hnsw-{b}" for b in available_backends()]
                for variant in variants:
                    kind = "own-hnsw" if variant.startswith("own-hnsw") else variant
                    kwargs: dict[str, Any] = {"M": M, "ef_construction": ef_construction}
                    if variant.startswith("own-hnsw"):
                        kwargs["compiler"] = variant.rsplit("-", 1)[-1]
                    index = make_index(kind, dim=vectors.shape[1], **kwargs)
                    index.build(vectors)
                    for ef in efs:
                        if hasattr(index, "set_ef_search"):
                            index.set_ef_search(ef)
                        best_qps = 0.0
                        hits = 0.0
                        for _ in range(max(reruns, 1)):
                            start = time.perf_counter()
                            preds = [set(index.search(query, k=k)[0]) for query in queries]
                            elapsed = time.perf_counter() - start
                            qps = len(queries) / elapsed if elapsed > 0 else 0.0
                            rec = sum(
                                len(set(p) & t) / len(t) if t else 0.0
                                for p, t in zip(preds, truth, strict=False)
                            ) / len(queries)
                            if qps > best_qps:
                                best_qps = qps
                            hits = rec
                        results.append(
                            {
                                "backend": variant,
                                "M": M,
                                "ef_construction": ef_construction,
                                "ef_search": ef,
                                "k": k,
                                "recall": round(hits, 4),
                                "qps": round(best_qps, 1),
                                "build_time_s": round(index.build_time_s, 3),
                                "size_bytes": index.size_bytes,
                                "vectors": sample,
                                "dim": int(vectors.shape[1]),
                                "queries": len(queries),
                            }
                        )
                        print(
                            f"  [sweep {variant:<16} ef={ef:<4}] "
                            f"recall@{k}={hits:.4f} qps={best_qps:.1f}"
                        )
                    del index
            except ImportError as exc:
                print(f"  [sweep] skipping {backend}: {exc}")
                continue

        return {
            "dataset": self.name,
            "metric": f"recall@{k}",
            "config": {"M": M, "ef_construction": ef_construction, "vectors": sample},
            "results": results,
        }

    # ------------------------------------------------------------- persistence
    def summary_table(self) -> str:
        from neuralsearch.eval.metrics import summarise_rows

        keys = ["Config", "nDCG@10", "Recall@100", "MRR@10", "p95 (ms)", "Index (MB)"]
        rows = []
        for record in sorted(self.records, key=lambda r: -r["metrics"].get("nDCG@10", 0)):
            rows.append(
                {
                    "Config": record["config"],
                    "nDCG@10": f"{record['metrics'].get('nDCG@10', 0):.4f}",
                    "Recall@100": f"{record['metrics'].get('Recall@100', 0):.4f}",
                    "MRR@10": f"{record['metrics'].get('MRR@10', 0):.4f}",
                    "p95 (ms)": f"{record['latency']['p95_ms']:.1f}",
                    "Index (MB)": f"{record['index'].get('size_bytes', 0) / 1e6:.1f}",
                }
            )
        return summarise_rows(rows, keys)


class _QueryView:
    """A dataset view limited to the selected query ids (for subset runs)."""

    def __init__(self, dataset: BEIRDataset, query_ids: Sequence[str]) -> None:
        self.name = dataset.name
        self._dataset = dataset
        self._query_ids = set(query_ids)
        self.queries = {qid: dataset.queries[qid] for qid in query_ids if qid in dataset.queries}
        self.qrels = {qid: dataset.qrels[qid] for qid in query_ids if qid in dataset.qrels}
