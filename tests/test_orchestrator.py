"""Unit tests for research agent orchestration and explainable reasoning.
"""

import pytest
from src.agent.orchestrator import get_research_orchestrator


def test_orchestrator_comparison_question():
    orchestrator = get_research_orchestrator()
    q = "How do MemGPT and Generative Agents approach memory differently?"
    res = orchestrator.answer_question(q)

    assert res["is_grounded"] is True
    assert "answer" in res
    assert len(res["answer"]) > 100
    assert "MemGPT" in res["answer"]
    assert "Generative Agents" in res["answer"]
    assert len(res["graph_paths"]) >= 1


def test_orchestrator_kg_retrieval_question():
    orchestrator = get_research_orchestrator()
    q = "Which papers discuss knowledge graphs as part of retrieval or memory?"
    res = orchestrator.answer_question(q)

    assert res["is_grounded"] is True
    assert "HippoRAG" in res["answer"] or "GraphRAG" in res["answer"]


def test_orchestrator_out_of_scope_question():
    orchestrator = get_research_orchestrator()
    q = "What is the secret recipe for baking vanilla cupcakes?"
    res = orchestrator.answer_question(q)

    assert res["is_out_of_scope"] is True
    assert (
        "Insufficient evidence in the uploaded document" in res["answer"]
        or "outside the verified research domain" in res["answer"]
    )
    assert len(res["citations"]) == 0


def test_orchestrator_document_scoped_question():
    orchestrator = get_research_orchestrator()
    # Query specific paper ID
    res = orchestrator.answer_question(
        "What is the memory stream equation and reflection mechanism?",
        paper_id="paper:2304.03442"
    )
    assert res["is_grounded"] is True
    assert len(res["citations"]) >= 1
    # Check all citations belong to the scoped paper
    for cit in res["citations"]:
        assert cit["paper"] == "Generative Agents: Interactive Simulacra of Human Behavior"
