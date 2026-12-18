"""Measure incremental graph updates against a cold rebuild on a real corpus.

    python benchmarks/evaluate_graph_incremental.py --dataset scifact

Builds the entity-passage graph for all but the last three SciFact passages,
then adds those three, removes five passages from the middle and replaces two
passages. New passages are the only ones extracted; document frequencies,
the kept-entity set and every edge weight are recomputed from cached
per-passage counts. The final graph is compared with a cold build of the same
passages: nodes, edges, edge weights, dropped entities, entry-change ratios,
and the graph ranking on every query with the same BM25 seeds. The record is
written to ``results/<dataset>/graph_incremental.json``.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from neuralsearch.bench.pipeline import BenchmarkRunner  # noqa: E402
from neuralsearch.config import (  # noqa: E402
    RESULTS_DIR,
    git_dirty,
    git_sha,
    hardware_info,
    write_json,
)
from neuralsearch.eval.metrics import ndcg_at_k, recall_at_k  # noqa: E402
from neuralsearch.graph.build import (  # noqa: E402
    EntityPassageGraph,
    add_passages,
    build_graph,
    remove_passages,
    update_passages,
)
from neuralsearch.graph.entities import EntityExtractor  # noqa: E402
from neuralsearch.graph.retriever import GraphRetriever  # noqa: E402
from neuralsearch.lexical.retriever import BM25Retriever  # noqa: E402


def _edges(graph_obj: EntityPassageGraph) -> dict[tuple[str, str], float]:
    return {
        tuple(sorted((str(u), str(v)))): float(data["weight"])
        for u, v, data in graph_obj.graph.edges(data=True)
    }


def _snapshot(graph_obj: EntityPassageGraph) -> tuple[set[str], dict[tuple[str, str], float]]:
    return set(graph_obj.graph.nodes), _edges(graph_obj)


def _op_delta(
    before: tuple[set[str], dict[tuple[str, str], float]],
    after: tuple[set[str], dict[tuple[str, str], float]],
) -> dict[str, Any]:
    nodes_before, edges_before = before
    nodes_after, edges_after = after
    edge_keys_before = set(edges_before)
    edge_keys_after = set(edges_after)
    shared = edge_keys_before & edge_keys_after
    nodes_added = len(nodes_after - nodes_before)
    nodes_removed = len(nodes_before - nodes_after)
    edges_added = len(edge_keys_after - edge_keys_before)
    edges_removed = len(edge_keys_before - edge_keys_after)
    edges_reweighted = sum(1 for key in shared if edges_before[key] != edges_after[key])
    entries_before = len(nodes_before) + len(edges_before)
    entries_after = len(nodes_after) + len(edges_after)
    changed_entries = nodes_added + nodes_removed + edges_added + edges_removed
    changed_ratio = changed_entries / max(entries_before, entries_after, 1)
    return {
        "nodes_before": len(nodes_before),
        "nodes_after": len(nodes_after),
        "edges_before": len(edges_before),
        "edges_after": len(edges_after),
        "entries_before": entries_before,
        "entries_after": entries_after,
        "nodes_added": nodes_added,
        "nodes_removed": nodes_removed,
        "edges_added": edges_added,
        "edges_removed": edges_removed,
        "edges_reweighted": edges_reweighted,
        "changed_entries": changed_entries,
        "changed_ratio": round(changed_ratio, 8),
    }


def _graph_comparison(incremental: EntityPassageGraph, fresh: EntityPassageGraph) -> dict[str, Any]:
    inc_nodes = set(incremental.graph.nodes)
    new_nodes = set(fresh.graph.nodes)
    inc_edges = _edges(incremental)
    new_edges = _edges(fresh)
    shared = set(inc_edges) & set(new_edges)
    max_delta = max((abs(inc_edges[key] - new_edges[key]) for key in shared), default=0.0)
    return {
        "nodes_equal": inc_nodes == new_nodes,
        "edges_equal": set(inc_edges) == set(new_edges),
        "edge_weights_equal": inc_edges == new_edges,
        "max_weight_delta": round(max_delta, 12),
        "nodes": len(inc_nodes),
        "edges": len(inc_edges),
        "entity_doc_freq_equal": incremental.entity_doc_freq == fresh.entity_doc_freq,
        "dropped_entities_equal": incremental.dropped_entities == fresh.dropped_entities,
        "dropped_entities": incremental.dropped_entities,
        "texts_equal": dict(incremental.texts) == dict(fresh.texts),
    }


def _ranking_comparison(
    incremental: EntityPassageGraph,
    fresh: EntityPassageGraph,
    base: BM25Retriever,
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    k: int,
) -> dict[str, Any]:
    inc_retriever = GraphRetriever(incremental, base, hops=2)
    new_retriever = GraphRetriever(fresh, base, hops=2)
    top10_equal = 0
    top100_equal = 0
    ndcg_inc: list[float] = []
    ndcg_new: list[float] = []
    recall_inc: list[float] = []
    recall_new: list[float] = []
    for qid, query in queries.items():
        inc_hits = inc_retriever.search(query, k=k)
        new_hits = new_retriever.search(query, k=k)
        top100_equal += int(inc_hits == new_hits)
        top10_equal += int(inc_hits[:10] == new_hits[:10])
        judged = qrels.get(qid, {})
        ndcg_inc.append(ndcg_at_k(dict(inc_hits), judged, k=10))
        ndcg_new.append(ndcg_at_k(dict(new_hits), judged, k=10))
        recall_inc.append(recall_at_k(dict(inc_hits), judged, k=k))
        recall_new.append(recall_at_k(dict(new_hits), judged, k=k))
    n = max(len(queries), 1)
    return {
        "queries": len(queries),
        "depth": k,
        "top10_equal": top10_equal,
        "top100_equal": top100_equal,
        "ranking_identical": top100_equal == len(queries),
        "nDCG@10_incremental": round(sum(ndcg_inc) / n, 4),
        "nDCG@10_cold_rebuild": round(sum(ndcg_new) / n, 4),
        "nDCG@10_delta": round((sum(ndcg_inc) - sum(ndcg_new)) / n, 8),
        "Recall@100_incremental": round(sum(recall_inc) / n, 4),
        "Recall@100_cold_rebuild": round(sum(recall_new) / n, 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="scifact")
    parser.add_argument("--extractor", default="blank", choices=["auto", "spacy", "blank", "regex"])
    parser.add_argument("--model", default="en_core_web_sm")
    parser.add_argument("--limit-docs", type=int, default=None)
    parser.add_argument("--limit-queries", type=int, default=None)
    parser.add_argument("--k", type=int, default=100)
    args = parser.parse_args(argv)

    runner = BenchmarkRunner(
        args.dataset,
        limit_queries=args.limit_queries,
        max_docs=args.limit_docs,
        graph_extractor=args.extractor,
        graph_model=args.model,
    )
    ids = list(runner.doc_ids)
    texts = dict(runner.text_by_id)
    if len(ids) < 30:
        raise SystemExit("need at least 30 passages to exercise add, remove and replace")
    queries = {qid: runner.dataset.queries[qid] for qid in runner.query_ids}
    print(f"{len(ids)} passages, {len(queries)} queries, extractor={args.extractor}")

    extractor_backend = "regex" if args.extractor == "regex" else args.extractor

    def extractor() -> EntityExtractor:
        return EntityExtractor(backend=extractor_backend, model=args.model)

    initial_ids = ids[:-3]
    current = {doc_id: texts[doc_id] for doc_id in initial_ids}
    started = time.perf_counter()
    graph_obj = build_graph(current, extractor=extractor(), progress=False)
    build_s = time.perf_counter() - started
    print(
        f"  initial graph: {graph_obj.n_passages} passages, "
        f"{graph_obj.n_entities} entities in {build_s:.2f} s"
    )

    operations: list[dict[str, Any]] = []

    add_ids = ids[-3:]
    before = _snapshot(graph_obj)
    started = time.perf_counter()
    net_edges = add_passages(graph_obj, {doc_id: texts[doc_id] for doc_id in add_ids})
    elapsed = time.perf_counter() - started
    after = _snapshot(graph_obj)
    current.update({doc_id: texts[doc_id] for doc_id in add_ids})
    add_op = {
        "operation": "add",
        "passages": len(add_ids),
        "net_edges": net_edges,
        "elapsed_s": round(elapsed, 4),
        **_op_delta(before, after),
    }
    operations.append(add_op)
    print(
        f"  add {len(add_ids)}: {elapsed:.3f} s "
        f"(changed {add_op['changed_entries']} entries = {add_op['changed_ratio']:.4%})"
    )

    remove_ids = ids[100:105] if len(ids) > 105 else ids[10:15]
    before = _snapshot(graph_obj)
    started = time.perf_counter()
    nodes_removed = remove_passages(graph_obj, remove_ids)
    elapsed = time.perf_counter() - started
    after = _snapshot(graph_obj)
    for doc_id in remove_ids:
        current.pop(doc_id, None)
    remove_op = {
        "operation": "remove",
        "passages": len(remove_ids),
        "passage_nodes_removed": nodes_removed,
        "elapsed_s": round(elapsed, 4),
        **_op_delta(before, after),
    }
    operations.append(remove_op)
    print(
        f"  remove {len(remove_ids)}: {elapsed:.3f} s "
        f"(changed {remove_op['changed_entries']} entries = {remove_op['changed_ratio']:.4%})"
    )

    replace_ids = ids[200:202] if len(ids) > 202 else ids[20:22]
    replacements = {
        doc_id: texts[doc_id] + " Framingham Cohort Study confirmed Aspirin efficacy."
        for doc_id in replace_ids
    }
    before = _snapshot(graph_obj)
    started = time.perf_counter()
    removed_nodes, net_edges = update_passages(graph_obj, remove=replace_ids, add=replacements)
    elapsed = time.perf_counter() - started
    after = _snapshot(graph_obj)
    current.update(replacements)
    replace_op = {
        "operation": "replace",
        "passages": len(replace_ids),
        "passage_nodes_removed": removed_nodes,
        "net_edges": net_edges,
        "elapsed_s": round(elapsed, 4),
        **_op_delta(before, after),
    }
    operations.append(replace_op)
    print(
        f"  replace {len(replace_ids)}: {elapsed:.3f} s "
        f"(changed {replace_op['changed_entries']} entries = {replace_op['changed_ratio']:.4%})"
    )

    started = time.perf_counter()
    fresh = build_graph(current, extractor=extractor(), progress=False)
    rebuild_s = time.perf_counter() - started
    comparison = _graph_comparison(graph_obj, fresh)

    base = BM25Retriever(list(current), [current[doc_id] for doc_id in current])
    ranking = _ranking_comparison(graph_obj, fresh, base, queries, runner.qrels, args.k)

    cache_counts = graph_obj.passage_entities
    payload = {
        "dataset": args.dataset,
        "documents": len(ids),
        "final_documents": len(current),
        "queries": len(queries),
        "extractor": args.extractor,
        "model": args.model,
        "initial_build_s": round(build_s, 3),
        "cold_rebuild_s": round(rebuild_s, 3),
        "operations": operations,
        "graph": comparison,
        "rankings": ranking,
        "cache": {
            "passages": len(cache_counts),
            "counted_entities": sum(len(counts) for counts in cache_counts.values()),
            "distinct_entities": len({e for counts in cache_counts.values() for e in counts}),
        },
        "provenance": {
            "git_sha": git_sha(),
            "git_dirty": git_dirty(),
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "hardware": hardware_info(),
            "command": " ".join(sys.argv),
            "seed": runner.seed,
        },
    }
    out = RESULTS_DIR / args.dataset / "graph_incremental.json"
    write_json(out, payload)
    print(
        f"  graph equal={comparison['edges_equal'] and comparison['edge_weights_equal']} "
        f"rankings identical={ranking['ranking_identical']} ({ranking['top100_equal']}/"
        f"{ranking['queries']}), nDCG@10={ranking['nDCG@10_incremental']:.4f}"
    )
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
