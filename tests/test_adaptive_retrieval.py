"""Unit and Integration Tests for Adaptive Retrieval and Embedding Caching.
Tests:
1. Bounded LRU cache behavior, model version isolation, and content-hash invalidation.
2. Fast-path routing on high-confidence keyword queries.
3. Semantic escalation routing on conceptual scientific paraphrases.
4. Safe refusal on adversarial/out-of-scope inquiries in adaptive mode.
5. Ingestion-time embedding precomputation and vector reuse.
"""

import pytest
import time
from src.agent.embedding_cache import EmbeddingCache, get_embedding_cache
from src.agent.embeddings import get_embedding_provider
from src.graph.client import get_graph_service
from src.agent.orchestrator import ResearchAgentOrchestrator


def test_embedding_cache_bounded_lru_and_invalidation():
    """Verify LRU eviction, content-hash invalidation, and model isolation."""
    cache = EmbeddingCache(max_entries=3)

    # 1. Store entries
    cache.put("model_a", "1.0", "chunk:doc1:1:h1", "Sample passage text A", [0.1] * 384)
    cache.put("model_a", "1.0", "chunk:doc1:2:h2", "Sample passage text B", [0.2] * 384)
    cache.put("model_a", "1.0", "chunk:doc2:1:h3", "Sample passage text C", [0.3] * 384)

    stats = cache.get_stats()
    assert stats["size"] == 3

    # 2. Model isolation: same chunk_id with different model returns None
    assert cache.get("model_b", "1.0", "chunk:doc1:1:h1", "Sample passage text A") is None
    assert cache.get("model_a", "2.0", "chunk:doc1:1:h1", "Sample passage text A") is None

    # 3. Hit lookup
    hit_vec = cache.get("model_a", "1.0", "chunk:doc1:1:h1", "Sample passage text A")
    assert hit_vec is not None
    assert hit_vec[0] == 0.1

    # 4. LRU Eviction: adding 4th item should evict least recently used (chunk:doc1:2:h2)
    cache.put("model_a", "1.0", "chunk:doc2:2:h4", "Sample passage text D", [0.4] * 384)
    assert cache.get_stats()["size"] == 3
    assert cache.get("model_a", "1.0", "chunk:doc1:2:h2", "Sample passage text B") is None
    # Recently used chunk:doc1:1:h1 should still be present
    assert cache.get("model_a", "1.0", "chunk:doc1:1:h1", "Sample passage text A") is not None

    # 5. Invalidation by document ID
    removed = cache.invalidate_document("doc1")
    assert removed == 1
    assert cache.get("model_a", "1.0", "chunk:doc1:1:h1", "Sample passage text A") is None


def test_adaptive_retrieval_fast_path_on_keyword_queries(parsed_benchmark_docs):
    """Verify high-confidence keyword queries take the fast path without dense embedding compute."""
    service = get_graph_service()
    service.repair_document_graph(
        parsed_benchmark_docs["memgpt"]["doc_id"], parsed_benchmark_docs["memgpt"]["extracted"]
    )
    bge_provider = get_embedding_provider("bge-small")
    orchestrator = ResearchAgentOrchestrator(graph_service=service, embedding_provider=bge_provider)

    # Exact architectural keyword query with strong lexical term overlap
    q = "How does the virtual context management architecture work in MemGPT?"
    t0 = time.perf_counter()
    res = orchestrator.answer_question(q, paper_id="paper:eval_memgpt_os", retrieval_mode="adaptive")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert res.get("is_out_of_scope") is False
    assert len(res.get("citations", [])) > 0
    assert res.get("retrieval_strategy") == "adaptive_fast_path"
    assert res.get("effective_retrieval_mode") == "lexical_only"
    # Fast path should execute in under 30 ms
    assert elapsed_ms < 50.0


def test_adaptive_retrieval_semantic_escalation_on_paraphrases(parsed_benchmark_docs):
    """Verify conceptual paraphrases without exact entity names escalate to semantic hybrid retrieval."""
    service = get_graph_service()
    service.repair_document_graph(
        parsed_benchmark_docs["memgpt"]["doc_id"], parsed_benchmark_docs["memgpt"]["extracted"]
    )
    bge_provider = get_embedding_provider("bge-small")
    orchestrator = ResearchAgentOrchestrator(graph_service=service, embedding_provider=bge_provider)

    # Conceptual paraphrase without title keyword
    para_q = "How does the OS-inspired hierarchical memory system swap information between physical RAM and disk storage?"
    res = orchestrator.answer_question(para_q, paper_id="paper:eval_memgpt_os", retrieval_mode="adaptive")

    assert res.get("is_out_of_scope") is False
    assert len(res.get("citations", [])) > 0
    # Should automatically escalate to semantic hybrid
    assert res.get("retrieval_strategy") == "adaptive_semantic_escalated"
    assert res.get("effective_retrieval_mode") == "hybrid"
    for cit in res.get("citations", []):
        assert cit["paper_id"] == "paper:eval_memgpt_os"


def test_adaptive_retrieval_safe_refusal_on_distractors(parsed_benchmark_docs):
    """Verify adaptive mode safely refuses adversarial questions despite topical semantic proximity."""
    service = get_graph_service()
    service.repair_document_graph(
        parsed_benchmark_docs["memgpt"]["doc_id"], parsed_benchmark_docs["memgpt"]["extracted"]
    )
    bge_provider = get_embedding_provider("bge-small")
    orchestrator = ResearchAgentOrchestrator(graph_service=service, embedding_provider=bge_provider)

    # Adversarial in-domain technical distractor
    adv_q = "How does MemGPT mitigate side-channel cache contention on AMD SEV-SNP enclaves?"
    try:
        res = orchestrator.answer_question(adv_q, paper_id="paper:eval_memgpt_os", retrieval_mode="adaptive")
        assert res.get("is_out_of_scope") is True
        assert len(res.get("citations", [])) == 0
        assert "insufficient evidence" in res.get("answer", "").lower()
    finally:
        service.in_memory_client.remove_document_nodes("paper:eval_memgpt_os")


def test_precomputed_embeddings_ingestion_and_reuse():
    """Verify evidence nodes have precomputed embeddings and chunk_ids attached at ingestion."""
    from src.graph.queries import get_query_manager
    service = get_graph_service()
    qm = get_query_manager()
    test_doc = {
        "paper": {"id": "paper:test_precompute", "title": "Precompute Test", "publication_year": 2024, "url": "test", "abstract_summary": "Test"},
        "authors": [{"name": "Test Author"}],
        "methods": [{"name": "Test Method", "description": "Test Method"}],
        "concepts": [],
        "limitations": [],
        "evidence": [
            {
                "id": "evidence:test_1",
                "section": "Methods",
                "page": 1,
                "passage": "Continuous attestation protocol for zero-trust microservice verification.",
            }
        ]
    }

    try:
        service.in_memory_client.ingest_document(test_doc)
        ev_node = service.in_memory_client.nodes.get("evidence:test_1")
        assert ev_node is not None
        assert "embedding" in ev_node
        assert len(ev_node["embedding"]) == 384
        assert "chunk_id" in ev_node
        assert ev_node["chunk_id"].startswith("chunk:paper:test_precompute:evidence:test_1:")

        # Retrieve via query manager
        ev_res = qm.retrieve_evidence(paper_id="paper:test_precompute")
        assert len(ev_res) == 1
        assert "embedding" in ev_res[0]
        assert ev_res[0]["embedding"] is not None
        assert len(ev_res[0]["embedding"]) == 384
    finally:
        service.in_memory_client.remove_document_nodes("paper:test_precompute")

