"""Unit tests for graph client, query manager, and seeding idempotency.
"""

import pytest
from src.graph.client import get_graph_service
from src.graph.queries import get_query_manager
from src.ingestion.seed import seed_database


def test_graph_service_initialization():
    service = get_graph_service()
    status = service.get_connection_status()
    assert "mode" in status
    assert "is_live_neo4j" in status


def test_seed_database_idempotent():
    # First execution
    res1 = seed_database()
    assert res1["status"] == "success"

    # Second execution should succeed identically without duplication
    res2 = seed_database()
    assert res2["status"] == "success"


def test_get_graph_stats():
    qm = get_query_manager()
    stats = qm.get_stats()
    assert stats["papers"] == 5
    assert stats["authors"] >= 20
    assert stats["methods"] >= 5
    assert stats["concepts"] >= 15
    assert stats["relationships"] >= 50


def test_get_all_papers():
    qm = get_query_manager()
    papers = qm.get_all_papers()
    assert len(papers) == 5
    titles = [p["title"] for p in papers]
    assert any("Generative Agents" in t for t in titles)
    assert any("MemGPT" in t for t in titles)
    assert any("HippoRAG" in t for t in titles)
    assert any("Graph RAG" in t or "GraphRAG" in t for t in titles)
    assert any("A-MEM" in t for t in titles)
