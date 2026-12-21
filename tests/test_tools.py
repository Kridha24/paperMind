"""Unit tests for research tools: search, comparison, related research, and evidence.
"""

import pytest
from src.agent.tools import get_research_tools


def test_tool_search_papers():
    tools = get_research_tools()
    res = tools.search_papers("memory stream")
    assert res["count"] >= 1
    found = any("Generative Agents" in p["title"] for p in res["papers"])
    assert found
    assert len(res["graph_paths"]) >= 1


def test_tool_compare_methods():
    tools = get_research_tools()
    res = tools.compare_methods(["paper:2304.03442", "paper:2310.08560"])
    assert res["papers_compared"] == 2
    for rec in res["records"]:
        assert "method_name" in rec
        assert "limitations" in rec
        assert "concepts" in rec
    assert len(res["graph_paths"]) == 2


def test_tool_discover_related_research():
    tools = get_research_tools()
    res = tools.discover_related_research("paper:2405.14831")  # HippoRAG
    assert res["count"] >= 1
    # Verify related link exists
    dimensions = [r["shared_dimension"] for r in res["related_papers"]]
    assert any("Associative" in d or "Knowledge Graph" in d or "Long-Term" in d for d in dimensions)
    assert len(res["graph_paths"]) >= 1


def test_tool_retrieve_evidence():
    tools = get_research_tools()
    res = tools.retrieve_evidence()
    assert res["count"] >= 5
    for ev in res["evidence"]:
        assert "passage" in ev
        assert "source_url" in ev
        assert "section" in ev
