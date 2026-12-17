"""Multi-hop retrieval as personalised PageRank over the entity-passage graph.

The base retriever finds passages that match the query words. What it cannot do
is *walk*: "which drug treats the disease that X causes" needs two passages that
share no query terms. The graph supplies that walk. We personalise PageRank on
the k-hop neighbourhood of the seed passages and fuse the graph ranking back
into the seed ranking with RRF.

With ``query_entity_weight > 0`` the walk also starts from the query's own
entities, as HippoRAG does: every entity the extractor finds in the query that
is a node of the graph gets a share of the restart mass, weighted by its
specificity ``1 / degree`` so a rare bridge entity outweighs a common one. The
default of 0 keeps the recorded ``graph-hybrid-ppr`` numbers unchanged.
"""

from __future__ import annotations

from typing import Any

import networkx as nx

from neuralsearch.graph.build import (
    EntityPassageGraph,
    entity_node,
    is_passage,
    passage_node,
    strip_prefix,
)
from neuralsearch.graph.entities import EntityExtractor, normalise_entity
from neuralsearch.hybrid.rrf import reciprocal_rank_fusion
from neuralsearch.retrieval import Retriever


class GraphRetriever:
    """Dense/lexical seeds + graph expansion, fused with RRF."""

    name = "graph"

    def __init__(
        self,
        graph_obj: EntityPassageGraph,
        base: Retriever,
        hops: int = 2,
        alpha: float = 0.85,
        seed_k: int = 30,
        neighbour_cap: int = 2000,
        k_rrf: int = 60,
        weight: float = 0.7,
        extractor: EntityExtractor | None = None,
        label: str | None = None,
        query_entity_weight: float = 0.0,
    ) -> None:
        if not 0.0 <= query_entity_weight < 1.0:
            raise ValueError("query_entity_weight must be in [0, 1)")
        self.query_entity_weight = query_entity_weight
        self.graph_obj = graph_obj
        self.base = base
        self.hops = max(1, hops)
        self.alpha = alpha
        self.seed_k = seed_k
        self.neighbour_cap = neighbour_cap
        self.k_rrf = k_rrf
        self.weight = weight
        self.extractor = extractor or graph_obj.extractor or EntityExtractor()
        if label:
            self.name = label

    # ------------------------------------------------------------------ search
    def query_entity_nodes(self, query: str) -> dict[str, float]:
        """Graph entity nodes named in the query, weighted by ``1 / degree``."""
        graph = self.graph_obj.graph
        weights: dict[str, float] = {}
        for entity in self.extractor.extract(query):
            node = entity_node(normalise_entity(entity) or entity)
            if node in graph:
                weights[node] = 1.0 / max(1, graph.degree(node))
        return weights

    def _graph_ranking(
        self, seed_hits: list[tuple[str, float]], query: str | None = None
    ) -> list[tuple[str, float]]:
        graph = self.graph_obj.graph
        if not seed_hits:
            return []

        personalisation: dict[str, float] = {}
        frontier = [passage_node(doc_id) for doc_id, _ in seed_hits[: self.seed_k]]
        frontier = [node for node in frontier if node in graph]
        for rank, node in enumerate(frontier):
            personalisation[node] = personalisation.get(node, 0.0) + 1.0 / (rank + 1)
        if not personalisation:
            return []
        if query and self.query_entity_weight > 0:
            entities = self.query_entity_nodes(query)
            if entities:
                # Split the restart mass: (1 - w) on seed passages, w on entities.
                seed_total = sum(personalisation.values())
                entity_total = sum(entities.values())
                w = self.query_entity_weight
                personalisation = {n: (1 - w) * v / seed_total for n, v in personalisation.items()}
                for node, value in entities.items():
                    personalisation[node] = (
                        personalisation.get(node, 0.0) + w * value / entity_total
                    )
                frontier = frontier + list(entities)

        # Restrict PageRank to the k-hop neighbourhood: cheaper and on-topic.
        neighbourhood: set[str] = set(frontier)
        current = set(frontier)
        for _ in range(self.hops):
            nxt: set[str] = set()
            for node in current:
                nxt.update(graph.neighbors(node))
            neighbourhood |= nxt
            current = nxt
            if len(neighbourhood) > self.neighbour_cap:
                break

        subgraph = graph.subgraph(neighbourhood)
        try:
            ranks = nx.pagerank(
                subgraph, alpha=self.alpha, personalization=personalisation, max_iter=100, tol=1e-6
            )
        except nx.PowerIterationFailedConvergence:  # pragma: no cover - rare
            ranks = {node: personalisation.get(node, 0.0) for node in subgraph.nodes}

        passages = [
            (strip_prefix(node), score) for node, score in ranks.items() if is_passage(node)
        ]
        passages.sort(key=lambda kv: -kv[1])
        return passages

    def expand(
        self, seeds: list[tuple[str, float]], k: int = 100, query: str | None = None
    ) -> list[tuple[str, float]]:
        """Fuse a seed ranking with the graph walk from those seeds (and the query's entities)."""
        graph_rank = self._graph_ranking(seeds, query)
        if not graph_rank:
            return seeds[:k]
        return reciprocal_rank_fusion(
            [seeds, graph_rank], k=self.k_rrf, weights=[1.0, self.weight], top_k=k
        )

    def search(self, query: str, k: int = 100) -> list[tuple[str, float]]:
        seeds = self.base.search(query, k=max(self.seed_k, k))
        return self.expand(seeds, k=k, query=query)

    # ----------------------------------------------------------------- explain
    def bridging_path(
        self, source_doc: str, target_doc: str, max_length: int = 6
    ) -> list[str] | None:
        """Shortest alternating passage -> entity -> passage path between two docs."""
        graph = self.graph_obj.graph
        source, target = passage_node(source_doc), passage_node(target_doc)
        if source not in graph or target not in graph:
            return None
        try:
            path = nx.shortest_path(graph, source, target)
        except nx.NetworkXNoPath:
            return None
        if len(path) > max_length:
            return None
        readable: list[str] = []
        for node in path:
            readable.append(
                f"passage:{strip_prefix(node)}"
                if is_passage(node)
                else f"entity:{strip_prefix(node)}"
            )
        return readable

    def explain(self, query: str, doc_id: str, k: int = 10) -> dict[str, Any]:
        """Why did this passage come back? Seed list plus graph bridge."""
        seeds = self.base.search(query, k=self.seed_k)
        seed_ids = [doc_id_seed for doc_id_seed, _ in seeds]
        graph_rank = dict(self._graph_ranking(seeds))
        path = None
        if seed_ids and doc_id != seed_ids[0]:
            path = self.bridging_path(seed_ids[0], doc_id)
        query_entities = [e for e in self.extractor.extract(query)]
        shared = [
            entity
            for entity in self.graph_obj.entities_for(doc_id)
            if any(
                normalise_entity(query_entities[i]) in entity for i in range(len(query_entities))
            )
        ]
        return {
            "doc_id": doc_id,
            "seed_rank": (seed_ids.index(doc_id) + 1) if doc_id in seed_ids else None,
            "graph_score": round(graph_rank.get(doc_id, 0.0), 6),
            "path": path,
            "query_entities": query_entities,
            "doc_entities": self.graph_obj.entities_for(doc_id)[:20],
            "shared_entities": shared,
        }

    def stats(self) -> dict[str, Any]:
        base_stats = dict(self.base.stats())
        return {
            "backend": f"graph+{base_stats.get('backend', 'base')}",
            "hops": self.hops,
            "alpha": self.alpha,
            "seed_k": self.seed_k,
            "k_rrf": self.k_rrf,
            "weight": self.weight,
            "graph": self.graph_obj.stats(),
        }
