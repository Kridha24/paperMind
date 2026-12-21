"""Regression tests for EAGR post-Phase 2 fixes.

Verifies:
1. Method extraction discovers multiple named methods with source-backed evidence.
2. Concept extraction rejects title fragments (e.g. 'Aware Graph Retrieval') and meta-document terms (e.g. 'Synthetic Evaluation Paper').
3. Graph traversal produces 0 limitation paths when document has 0 limitations (no fabricated 'Scalability bounds').
4. Evidence citations contain substantive sentences and exclude page headers ('Page 1 of 8') or affiliations.
5. All graph claims, nodes, and citations strictly isolate to the currently selected active document.
"""

import pytest
from src.ingestion.extractor import ResearchEntityExtractor
from src.agent.tools import ResearchTools
from src.agent.orchestrator import get_research_orchestrator
from src.graph.client import get_graph_service


@pytest.fixture
def eagr_paper_data():
    eagr_text = (
        "EAGR: Explicit Action Graph Routing for Efficient Agent Trajectories\n"
        "Alex Mercer, Elena Rostova\n"
        "Department of Autonomous Systems, Institute of AI\n"
        "Page 1 of 8\n\n"
        "Abstract\n"
        "Autonomous agents require structured planning. We propose Explicit Action Graph Routing (EAGR), "
        "an architectural paradigm that pre-computes valid action trees using structured state-action graphs.\n\n"
        "1. Introduction\n"
        "Recent work in Synthetic Evaluation Paper models shows that agent trajectory planning is computationally demanding. "
        "In this paper, we develop a comprehensive graph routing framework.\n\n"
        "2. Section-Aware Evidence Chunking\n"
        "Section-Aware Evidence Chunking partitions unstructured text into semantic blocks based on header hierarchy. "
        "This method ensures that structural boundary context is preserved during vector and graph indexing.\n\n"
        "3. Provenance-Constrained Graph Retrieval\n"
        "Provenance-Constrained Graph Retrieval prunes traversal paths that violate document-scoping invariants. "
        "Specifically, the retrieval algorithm operates by filtering candidates through verified Neo4j provenance boundaries.\n\n"
        "4. Empirical Findings\n"
        "We evaluate EAGR across 500 benchmarks. The framework achieves 94.2% trajectory accuracy."
    )
    pages = [
        {
            "page": 1,
            "text": (
                "Page 1 of 8\nAlex Mercer, Elena Rostova\nDepartment of Autonomous Systems\n\n"
                "Abstract\nAutonomous agents require structured planning. We propose Explicit Action Graph Routing (EAGR), "
                "an architectural paradigm that pre-computes valid action trees."
            )
        },
        {
            "page": 2,
            "text": (
                "2. Section-Aware Evidence Chunking\n"
                "Section-Aware Evidence Chunking partitions unstructured text into semantic blocks based on header hierarchy.\n\n"
                "3. Provenance-Constrained Graph Retrieval\n"
                "Provenance-Constrained Graph Retrieval prunes traversal paths that violate document-scoping invariants."
            )
        }
    ]
    data = {
        "text": eagr_text,
        "title_hint": "EAGR: Explicit Action Graph Routing for Efficient Agent Trajectories",
        "pages": pages,
        "doc_id": "paper:test_eagr_regression"
    }
    yield data

    # Teardown: isolate test by removing test document nodes from graph
    service = get_graph_service()
    service.remove_document(data["doc_id"])


def test_multiple_named_methods_extraction(eagr_paper_data):
    """Issue 1: Ensure named methods are not undercounted."""
    extractor = ResearchEntityExtractor()
    extracted = extractor.extract_entities(
        text=eagr_paper_data["text"],
        title_hint=eagr_paper_data["title_hint"],
        pages=eagr_paper_data["pages"],
        doc_id=eagr_paper_data["doc_id"]
    )

    method_names = [m["name"] for m in extracted["methods"]]
    assert len(method_names) >= 2, f"Expected multiple named methods, got: {method_names}"
    
    # Must extract Section-Aware Evidence Chunking
    assert any("Section-Aware Evidence Chunking" in m for m in method_names), \
        f"Missing 'Section-Aware Evidence Chunking' in {method_names}"
    
    # Must extract Provenance-Constrained Graph Retrieval
    assert any("Provenance-Constrained Graph Retrieval" in m for m in method_names), \
        f"Missing 'Provenance-Constrained Graph Retrieval' in {method_names}"

    # Each method must have a substantive passage and valid page number
    for m in extracted["methods"]:
        assert len(m["passage"]) > 20
        assert m["page"] in (1, 2)


def test_concept_candidate_filtering_and_no_amputated_fragments(eagr_paper_data):
    """Issue 2: Ensure concept extraction does not produce amputated fragments or meta-document terms."""
    extractor = ResearchEntityExtractor()
    extracted = extractor.extract_entities(
        text=eagr_paper_data["text"],
        title_hint=eagr_paper_data["title_hint"],
        pages=eagr_paper_data["pages"],
        doc_id=eagr_paper_data["doc_id"]
    )

    concept_names = [c["canonical_name"] for c in extracted["concepts"]]

    # Reject amputated fragments caused by hyphen boundaries
    assert "Aware Graph Retrieval" not in concept_names
    assert "Aware Evidence Chunking" not in concept_names
    assert "Constrained Graph Retrieval" not in concept_names

    # Reject meta-document terms
    assert "Synthetic Evaluation Paper" not in concept_names
    assert "Evaluation Paper" not in concept_names
    for c in concept_names:
        assert not c.lower().endswith(" paper"), f"Forbidden meta term in concepts: {c}"


def test_zero_limitations_stats_consistent_with_graph_traversal(eagr_paper_data):
    """Issue 3: Ensure 0 limitations in document never produces a fabricated limitation traversal path."""
    extractor = ResearchEntityExtractor()
    extracted = extractor.extract_entities(
        text=eagr_paper_data["text"],
        title_hint=eagr_paper_data["title_hint"],
        pages=eagr_paper_data["pages"],
        doc_id=eagr_paper_data["doc_id"]
    )

    # Document has no empirical limitations
    assert len(extracted["limitations"]) == 0

    # Ingest into graph
    service = get_graph_service()
    service.ingest_document(extracted)

    # Inspect tool output
    tools = ResearchTools()
    comp = tools.compare_methods([eagr_paper_data["doc_id"]])
    paths = comp.get("graph_paths", [])

    # None of the paths should invent a limitation path
    for p in paths:
        assert "[:HAS_LIMITATION]" not in p["path_description"]
        assert "Scalability bounds" not in p["path_description"]
        for node in p.get("nodes", []):
            assert node.get("label") != "Limitation"


def test_evidence_citations_reject_page_headers_and_affiliations(eagr_paper_data):
    """Issue 4: Ensure evidence citations contain substantive supporting passages, not page headers."""
    extractor = ResearchEntityExtractor()
    extracted = extractor.extract_entities(
        text=eagr_paper_data["text"],
        title_hint=eagr_paper_data["title_hint"],
        pages=eagr_paper_data["pages"],
        doc_id=eagr_paper_data["doc_id"]
    )

    # Ingest
    service = get_graph_service()
    service.ingest_document(extracted)

    # Query orchestrator
    orchestrator = get_research_orchestrator()
    res = orchestrator.answer_question(
        "How does Section-Aware Evidence Chunking work?",
        paper_id=eagr_paper_data["doc_id"]
    )

    citations = res.get("citations", [])
    assert len(citations) > 0, "Expected at least one grounded citation"

    for cit in citations:
        passage = cit["passage"]
        # Must not be just a page header
        assert not passage.strip().lower().startswith("page 1 of")
        # Must not be an affiliation header
        assert "department of autonomous systems" not in passage.lower()
        # Must be substantive text
        assert len(passage) >= 40
        # All citations must belong to active document
        assert cit["paper_id"] == eagr_paper_data["doc_id"]


def test_active_document_isolation_and_graph_claims(eagr_paper_data):
    """Constraint: Verify graph claims, nodes, and citations strictly isolate to the active document."""
    extractor = ResearchEntityExtractor()
    extracted = extractor.extract_entities(
        text=eagr_paper_data["text"],
        title_hint=eagr_paper_data["title_hint"],
        pages=eagr_paper_data["pages"],
        doc_id=eagr_paper_data["doc_id"]
    )
    service = get_graph_service()
    service.ingest_document(extracted)

    orchestrator = get_research_orchestrator()
    res = orchestrator.answer_question(
        "What methods are proposed and what are their architectures?",
        paper_id=eagr_paper_data["doc_id"]
    )

    # Citations must all be scoped to the active document
    for c in res.get("citations", []):
        assert c["paper_id"] == eagr_paper_data["doc_id"]

    # Traversal graph paths must only reference the active paper
    for path in res.get("graph_paths", []):
        for node in path.get("nodes", []):
            if node.get("label") == "Paper":
                assert node.get("id") == eagr_paper_data["doc_id"]
