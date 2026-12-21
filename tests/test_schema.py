"""Unit tests for schema validation models and constraints.
"""

import pytest
from src.graph.schema import (
    PaperNode, AuthorNode, MethodNode, ConceptNode, LimitationNode,
    EvidenceNode, ClaimNode, PaperRelationship, SCHEMA_CONSTRAINTS, SCHEMA_INDEXES
)


def test_paper_node_validation():
    paper = PaperNode(
        id="paper:2304.03442",
        title="Generative Agents: Interactive Simulacra of Human Behavior",
        publication_year=2023,
        url="https://arxiv.org/abs/2304.03442",
        abstract_summary="Test abstract."
    )
    assert paper.id == "paper:2304.03442"
    assert paper.publication_year == 2023


def test_limitation_node_validation():
    lim = LimitationNode(
        id="limitation:scalability_test",
        description="Linear context length growth.",
        category="Scalability"
    )
    assert lim.category == "Scalability"


def test_evidence_node_validation():
    ev = EvidenceNode(
        id="evidence:test_1",
        paper_id="paper:2304.03442",
        section="Section 3",
        passage="Direct excerpt text",
        source_url="https://arxiv.org/abs/2304.03442",
        provenance_type="full_text"
    )
    assert ev.provenance_type == "full_text"


def test_constraints_and_indexes_defined():
    assert len(SCHEMA_CONSTRAINTS) >= 7
    assert len(SCHEMA_INDEXES) >= 3
    for c in SCHEMA_CONSTRAINTS:
        assert "CREATE CONSTRAINT" in c
