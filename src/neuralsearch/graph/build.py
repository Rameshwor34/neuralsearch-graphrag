"""Entity-passage bipartite graph construction.

Nodes are passages (``p:<doc_id>``) and entities (``e:<entity>``). An edge means
"this entity occurs in this passage"; its weight is

```
w(e, p) = (1 + ln(tf(e, p))) * ln(1 + N / df(e))
```

so a term that appears once in a rare entity-heavy passage outweighs one that
appears everywhere. Very common entities are dropped: they link everything and
distinguish nothing.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from neuralsearch.graph.entities import EntityExtractor

PASSAGE_PREFIX = "p:"
ENTITY_PREFIX = "e:"


def passage_node(doc_id: str) -> str:
    return PASSAGE_PREFIX + doc_id


def entity_node(entity: str) -> str:
    return ENTITY_PREFIX + entity


def is_passage(node: str) -> bool:
    return node.startswith(PASSAGE_PREFIX)


def is_entity(node: str) -> bool:
    return node.startswith(ENTITY_PREFIX)


def strip_prefix(node: str) -> str:
    return node[2:] if node[:2] in {PASSAGE_PREFIX, ENTITY_PREFIX} else node


@dataclass
class EntityPassageGraph:
    """A bipartite graph plus the bookkeeping retrieval needs."""

    graph: Any  # networkx.Graph
    texts: Mapping[str, str] = field(default_factory=dict)
    extractor: EntityExtractor | None = None
    min_df: int = 1
    max_df_ratio: float = 0.25
    build_time_s: float = 0.0
    entity_doc_freq: dict[str, int] = field(default_factory=dict)
    dropped_entities: int = 0

    @property
    def n_passages(self) -> int:
        return sum(1 for node in self.graph.nodes if is_passage(node))

    @property
    def n_entities(self) -> int:
        return sum(1 for node in self.graph.nodes if is_entity(node))

    def entities_for(self, doc_id: str) -> list[str]:
        node = passage_node(doc_id)
        if node not in self.graph:
            return []
        return [strip_prefix(n) for n in self.graph.neighbors(node) if is_entity(n)]

    def passages_for(self, entity: str) -> list[str]:
        node = entity_node(entity)
        if node not in self.graph:
            return []
        return [strip_prefix(n) for n in self.graph.neighbors(node) if is_passage(n)]

    def stats(self) -> dict[str, Any]:
        degrees = [d for _, d in self.graph.degree()]
        return {
            "backend": "entity-passage-graph",
            "passages": self.n_passages,
            "entities": self.n_entities,
            "edges": int(self.graph.number_of_edges()),
            "avg_degree": round(sum(degrees) / max(len(degrees), 1), 2),
            "min_df": self.min_df,
            "max_df_ratio": self.max_df_ratio,
            "dropped_entities": self.dropped_entities,
            "build_time_s": round(self.build_time_s, 3),
            "extractor": (self.extractor.stats() if self.extractor else None),
        }


def build_graph(
    transactions: Mapping[str, str] | Sequence[tuple[str, str]],
    extractor: EntityExtractor | None = None,
    min_df: int = 1,
    max_df_ratio: float = 0.25,
    max_docs: int | None = None,
    progress: bool = True,
) -> EntityPassageGraph:
    """Build the bipartite graph from ``{doc_id: text}``."""
    import time

    import networkx as nx

    if isinstance(transactions, Mapping):
        items = list(transactions.items())
    else:
        items = list(transactions)
    if max_docs is not None:
        items = items[:max_docs]

    extractor = extractor or EntityExtractor()
    start = time.perf_counter()
    per_doc = extractor.extract_batch([text for _, text in items], progress=progress)

    doc_freq: dict[str, int] = {}
    for entities in per_doc:
        for entity in set(entities):
            doc_freq[entity] = doc_freq.get(entity, 0) + 1

    n_docs = len(items)
    # At least two documents: with a tiny corpus a 1-document cap would drop
    # every entity that could ever bridge two passages.
    cap = max(2, int(max_df_ratio * n_docs))
    kept = {
        entity for entity, df in doc_freq.items() if df >= min_df and df <= cap and len(entity) > 2
    }

    graph = nx.Graph()
    texts: dict[str, str] = {}
    for (doc_id, text), entities in zip(items, per_doc, strict=False):
        p_node = passage_node(doc_id)
        texts[doc_id] = text
        graph.add_node(p_node, kind="passage")
        for entity in set(entities):
            if entity not in kept:
                continue
            tf = entities.count(entity)
            df = doc_freq[entity]
            weight = (1.0 + math.log(tf)) * math.log(1.0 + n_docs / df)
            graph.add_node(entity_node(entity), kind="entity")
            graph.add_edge(p_node, entity_node(entity), weight=weight)

    # Drop passages that kept no entity links: they can still be retrieved by
    # the base retriever, but they add nothing to graph traversal.
    isolated = [node for node, deg in graph.degree() if is_passage(node) and deg == 0]
    graph.remove_nodes_from(isolated)

    return EntityPassageGraph(
        graph=graph,
        texts=texts,
        extractor=extractor,
        min_df=min_df,
        max_df_ratio=max_df_ratio,
        build_time_s=time.perf_counter() - start,
        entity_doc_freq={entity: df for entity, df in doc_freq.items() if entity in kept},
        dropped_entities=len(doc_freq) - len(kept),
    )


def save_graph(graph_obj: EntityPassageGraph, path: str) -> None:
    """Persist the graph with pickle (cache only, never committed)."""
    import pickle
    from pathlib import Path

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        pickle.dump(graph_obj, handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_graph(path: str) -> EntityPassageGraph:
    import pickle
    from pathlib import Path

    with Path(path).open("rb") as handle:
        loaded: EntityPassageGraph = pickle.load(handle)
    return loaded
