"""Entity-passage bipartite graph construction.

Nodes are passages (``p:<doc_id>``) and entities (``e:<entity>``). An edge means
"this entity occurs in this passage"; its weight is

```
w(e, p) = (1 + ln(tf(e, p))) * ln(1 + N / df(e))
```

so a term that appears once in a rare entity-heavy passage outweighs one that
appears everywhere. Very common entities are dropped: they link everything and
distinguish nothing.

With ``titles`` (``{doc_id: title}``, e.g. Wikipedia paragraphs) every passage is
also linked to the entity that names it, counted as ``title_tf`` mentions. A
passage that mentions "Marie Curie" then reaches the passage titled
"Marie Curie" in two steps, which is the hyperlink structure multi-hop questions
are written against. It needs no model and no LLM.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from neuralsearch.graph.entities import EntityExtractor, normalise_entity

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
    titles: Mapping[str, str] | None = None,
    title_tf: int = 2,
) -> EntityPassageGraph:
    """Build the bipartite graph from ``{doc_id: text}``.

    ``titles`` adds title links (see the module docstring); each passage's title
    entity counts as ``title_tf`` occurrences in that passage.
    """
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
    if titles:
        per_doc = [
            entities + [title] * max(1, title_tf) if title else entities
            for (doc_id, _), entities in zip(items, per_doc, strict=False)
            for title in [normalise_entity(titles.get(doc_id, ""))]
        ]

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


def add_passages(graph_obj: EntityPassageGraph, items: Mapping[str, str]) -> int:
    """Link new passages into an existing graph; returns the edges added.

    Entities keep the document frequencies counted at build time plus the new
    passages, and new edges use the same TF-IDF weight. Existing edge weights
    are not recomputed (that needs a rebuild), and entities that were dropped
    as too common at build time stay dropped.
    """
    if not items:
        return 0
    extractor = graph_obj.extractor or EntityExtractor()
    graph_obj.extractor = extractor
    per_doc = extractor.extract_batch(list(items.values()), progress=False)
    doc_freq = graph_obj.entity_doc_freq
    n_docs = graph_obj.n_passages + len(items)
    cap = max(2, int(graph_obj.max_df_ratio * n_docs))
    for entities in per_doc:
        for entity in set(entities):
            doc_freq[entity] = doc_freq.get(entity, 0) + 1

    texts = graph_obj.texts
    added = 0
    for (doc_id, text), entities in zip(items.items(), per_doc, strict=False):
        if isinstance(texts, dict):
            texts[doc_id] = text
        p_node = passage_node(doc_id)
        for entity in set(entities):
            df = doc_freq[entity]
            if len(entity) <= 2 or df < graph_obj.min_df or df > cap:
                continue
            tf = entities.count(entity)
            weight = (1.0 + math.log(tf)) * math.log(1.0 + n_docs / df)
            if p_node not in graph_obj.graph:
                graph_obj.graph.add_node(p_node, kind="passage")
            graph_obj.graph.add_node(entity_node(entity), kind="entity")
            graph_obj.graph.add_edge(p_node, entity_node(entity), weight=weight)
            added += 1
    return added


def remove_passages(graph_obj: EntityPassageGraph, doc_ids: Sequence[str]) -> int:
    """Drop passages and any entity left with no passage; returns nodes removed."""
    graph = graph_obj.graph
    removed = 0
    for doc_id in doc_ids:
        node = passage_node(doc_id)
        if node not in graph:
            continue
        entities = [n for n in graph.neighbors(node) if is_entity(n)]
        graph.remove_node(node)
        removed += 1
        for entity in entities:
            name = strip_prefix(entity)
            if name in graph_obj.entity_doc_freq:
                graph_obj.entity_doc_freq[name] = max(0, graph_obj.entity_doc_freq[name] - 1)
            if graph.degree(entity) == 0:
                graph.remove_node(entity)
                graph_obj.entity_doc_freq.pop(name, None)
        if isinstance(graph_obj.texts, dict):
            graph_obj.texts.pop(doc_id, None)
    return removed


GRAPH_FORMAT = "neuralsearch-graph"
GRAPH_FORMAT_VERSION = 1


class GraphCacheError(ValueError):
    """A graph cache file that is not a graph this version can read."""


def graph_to_dict(graph_obj: EntityPassageGraph) -> dict[str, Any]:
    """Plain-data form of the graph: JSON types only, no code objects."""
    extractor = graph_obj.extractor
    edges = [
        [strip_prefix(a), strip_prefix(b), float(data.get("weight", 1.0))]
        if is_passage(a)
        else [strip_prefix(b), strip_prefix(a), float(data.get("weight", 1.0))]
        for a, b, data in graph_obj.graph.edges(data=True)
    ]
    passages = [strip_prefix(n) for n in graph_obj.graph.nodes if is_passage(n)]
    entities = [strip_prefix(n) for n in graph_obj.graph.nodes if is_entity(n)]
    return {
        "format": GRAPH_FORMAT,
        "version": GRAPH_FORMAT_VERSION,
        "params": {
            "min_df": graph_obj.min_df,
            "max_df_ratio": graph_obj.max_df_ratio,
            "build_time_s": graph_obj.build_time_s,
            "dropped_entities": graph_obj.dropped_entities,
        },
        "extractor": (
            {
                "backend": extractor.backend,
                "model": extractor.model_name,
                "use_noun_chunks": extractor.use_noun_chunks,
                "min_chars": extractor.min_chars,
                "max_entities": extractor.max_entities,
            }
            if extractor is not None
            else None
        ),
        "passages": passages,
        "entities": entities,
        "edges": edges,
        "texts": dict(graph_obj.texts),
        "entity_doc_freq": dict(graph_obj.entity_doc_freq),
    }


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise GraphCacheError(message)


def graph_from_dict(data: Any) -> EntityPassageGraph:
    """Rebuild a graph from :func:`graph_to_dict` output, checking every field."""
    import networkx as nx

    _expect(isinstance(data, dict), "graph cache is not a JSON object")
    _expect(data.get("format") == GRAPH_FORMAT, "not a neuralsearch graph file")
    _expect(
        data.get("version") == GRAPH_FORMAT_VERSION,
        f"graph format version {data.get('version')!r} is not {GRAPH_FORMAT_VERSION}",
    )
    params = data.get("params")
    _expect(isinstance(params, dict), "missing params")
    passages = data.get("passages")
    entities = data.get("entities")
    edges = data.get("edges")
    texts = data.get("texts")
    doc_freq = data.get("entity_doc_freq")
    _expect(
        isinstance(passages, list) and all(isinstance(x, str) for x in passages), "bad passages"
    )
    _expect(
        isinstance(entities, list) and all(isinstance(x, str) for x in entities), "bad entities"
    )
    _expect(
        isinstance(texts, dict) and all(isinstance(v, str) for v in texts.values()), "bad texts"
    )
    _expect(
        isinstance(doc_freq, dict) and all(isinstance(v, int) for v in doc_freq.values()),
        "bad entity_doc_freq",
    )
    _expect(isinstance(edges, list), "bad edges")

    graph = nx.Graph()
    graph.add_nodes_from((passage_node(p) for p in passages), kind="passage")
    graph.add_nodes_from((entity_node(e) for e in entities), kind="entity")
    for edge in edges:
        _expect(
            isinstance(edge, list)
            and len(edge) == 3
            and isinstance(edge[0], str)
            and isinstance(edge[1], str)
            and isinstance(edge[2], int | float),
            f"bad edge {edge!r}",
        )
        p_node, e_node = passage_node(edge[0]), entity_node(edge[1])
        _expect(p_node in graph and e_node in graph, f"edge to unknown node {edge!r}")
        graph.add_edge(p_node, e_node, weight=float(edge[2]))

    extractor = None
    spec = data.get("extractor")
    if spec is not None:
        _expect(isinstance(spec, dict), "bad extractor")
        try:
            extractor = EntityExtractor(
                backend=str(spec["backend"]),
                model=str(spec["model"]),
                use_noun_chunks=bool(spec["use_noun_chunks"]),
                min_chars=int(spec["min_chars"]),
                max_entities=int(spec["max_entities"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise GraphCacheError(f"bad extractor: {exc}") from exc

    try:
        return EntityPassageGraph(
            graph=graph,
            texts=texts,
            extractor=extractor,
            min_df=int(params["min_df"]),
            max_df_ratio=float(params["max_df_ratio"]),
            build_time_s=float(params["build_time_s"]),
            entity_doc_freq=doc_freq,
            dropped_entities=int(params["dropped_entities"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise GraphCacheError(f"bad params: {exc}") from exc


def save_graph(graph_obj: EntityPassageGraph, path: str) -> None:
    """Write the graph as gzipped JSON (data only, safe to load from anywhere).

    The file is written to a temporary name and renamed, so a crash mid-write
    never leaves a half file that a later start would try to read.
    """
    import gzip
    import json
    import os
    from pathlib import Path

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + f".tmp{os.getpid()}")
    with gzip.open(tmp, "wt", encoding="utf-8") as handle:
        json.dump(graph_to_dict(graph_obj), handle, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, target)


def load_graph(path: str) -> EntityPassageGraph:
    """Read a graph written by :func:`save_graph`.

    Raises :class:`GraphCacheError` for anything that is not such a file (a
    truncated download, an old pickle cache, a hand-edited file). No code from
    the file is ever run.
    """
    import gzip
    import json
    from pathlib import Path

    try:
        with gzip.open(Path(path), "rt", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, EOFError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GraphCacheError(f"{path}: not a readable graph file ({exc})") from exc
    return graph_from_dict(data)
