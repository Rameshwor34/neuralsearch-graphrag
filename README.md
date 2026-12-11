# NeuralSearch + GraphRAG

Retrieval quality caps every RAG and agent system. Most projects treat a vector
database as a black box and never measure what the retrieval layer actually
costs or returns. NeuralSearch + GraphRAG builds the full stack in the open —
own BM25, dense encoders, hybrid fusion, cross-encoder reranking, an HNSW index
written from scratch (Python, then a C++ core via pybind11) and a GraphRAG layer
with entity graphs and community summaries — and measures every configuration
with nDCG@10, Recall@100, MRR, p95 latency, index size and build time on BEIR
SciFact and FiQA, plus multi-hop supporting-fact recall on HotpotQA / MuSiQue.
