"""Regression tests for paper-agnostic extraction, document isolation,
author header filtering, and runtime engine status disclosure.
"""

import pytest
from src.ingestion.extractor import ResearchEntityExtractor
from src.graph.client import get_graph_service
from src.graph.queries import get_query_manager
from src.agent.orchestrator import get_research_orchestrator


def test_author_parsing_rejects_page_headers_and_numbers():
    """Verify that page headers like 'Page 1 of 12' or 'Page 1' are rejected as authors."""
    extractor = ResearchEntityExtractor()

    # Case A: Document starting with a page number / header line
    text_with_page_header = (
        "EAGR: Explicit Action Graph Routing for Efficient Agent Trajectories\n"
        "Page 1 of 12\n"
        "Abstract\n"
        "We propose Explicit Action Graph Routing (EAGR), an architectural paradigm for autonomous agents."
    )
    pages = [{"page": 1, "text": text_with_page_header}]
    extracted = extractor.extract_entities(
        text=text_with_page_header,
        title_hint="EAGR: Explicit Action Graph Routing for Efficient Agent Trajectories",
        pages=pages,
        doc_id="paper:test_author_header_doc"
    )

    authors = extracted["authors"]
    author_names = [a["name"] for a in authors]
    # 'Page' or 'Page 1' must never be extracted as an author name
    assert "Page" not in author_names
    assert "Page 1" not in author_names
    assert "Page 1 of 12" not in author_names
    # Falls back cleanly to Unknown without fabricating names
    assert author_names == ["Unknown"]

    # Case B: Document with real authors
    text_with_real_authors = (
        "EAGR: Explicit Action Graph Routing for Efficient Agent Trajectories\n"
        "Alex Mercer, Elena Rostova\n"
        "Abstract\n"
        "We propose Explicit Action Graph Routing (EAGR)..."
    )
    extracted_real = extractor.extract_entities(
        text=text_with_real_authors,
        title_hint="EAGR: Explicit Action Graph Routing for Efficient Agent Trajectories",
        pages=[{"page": 1, "text": text_with_real_authors}],
        doc_id="paper:test_real_author_doc"
    )
    real_names = [a["name"] for a in extracted_real["authors"]]
    assert "Alex Mercer" in real_names
    assert "Elena Rostova" in real_names


def test_eagr_architecture_qa_has_no_memgpt_contamination():
    """Verify that querying a synthetic EAGR document does NOT produce any MemGPT architecture."""
    eagr_text = (
        "EAGR: Explicit Action Graph Routing for Efficient Agent Trajectories\n"
        "Alex Mercer, Elena Rostova\n"
        "Abstract\n"
        "Autonomous web agents struggle with non-deterministic transition spaces. "
        "We propose Explicit Action Graph Routing (EAGR), an architectural paradigm that pre-computes "
        "valid action trees using structured state-action graphs.\n\n"
        "2. EAGR Architecture\n"
        "The core architecture of EAGR operates in three modules: Action Tree Planner, Invariant Verifier, and Fast Path Router. "
        "The Action Tree Planner prunes unpromising branch transitions before tool execution.\n\n"
        "3. Methodology\n"
        "Explicit action graphs are constructed by mapping state observations to directed transition edges."
    )
    pages = [
        {"page": 1, "text": eagr_text[:380]},
        {"page": 2, "text": eagr_text[380:]}
    ]

    extractor = ResearchEntityExtractor()
    extracted = extractor.extract_entities(
        text=eagr_text,
        title_hint="EAGR: Explicit Action Graph Routing for Efficient Agent Trajectories",
        pages=pages,
        doc_id="paper:test_eagr_clean"
    )

    # Ingest EAGR into graph
    service = get_graph_service()
    service.ingest_document(extracted)

    orchestrator = get_research_orchestrator()
    ans = orchestrator.answer_question(
        "How does the architecture work and what mechanisms are proposed?",
        paper_id="paper:test_eagr_clean"
    )

    answer_text = ans["answer"]

    # 1. EAGR-specific method and mechanisms must be grounded in EAGR
    assert "EAGR" in answer_text or "Explicit Action Graph Routing" in answer_text

    # 2. STRICT NON-CONTAMINATION: Absolutely zero MemGPT components must appear
    memgpt_leak_terms = [
        "MemGPT",
        "Main Context",
        "External Context",
        "Working Context",
        "Queue Manager",
        "Memory Pressure",
        "Function Executor",
        "FIFO queue",
        "FIFO message queue",
        "Recall Storage",
        "Archival Storage"
    ]
    for term in memgpt_leak_terms:
        assert term not in answer_text, f"Contamination defect detected: '{term}' found in EAGR answer!"

    # 3. All citations must belong to the EAGR document
    for cit in ans["citations"]:
        assert cit["paper_id"] == "paper:test_eagr_clean"
        assert cit["page"] in (1, 2)


def test_memgpt_architecture_qa_legitimate_evidence_remains_available():
    """Verify that querying a real MemGPT document still accesses legitimate MemGPT mechanisms."""
    memgpt_text = (
        "MemGPT: Towards LLMs as Operating Systems\n"
        "Charles Packer, Sarah Wooders\n"
        "Abstract\n"
        "Large language models are constrained by limited context windows. To enable using context beyond "
        "limited context windows, we propose virtual context management, a technique inspired by hierarchical "
        "memory management in traditional operating systems.\n\n"
        "2. Architecture\n"
        "The architecture operates through virtual context management where active memory is stored in working context."
    )
    pages = [
        {"page": 1, "text": memgpt_text[:320]},
        {"page": 2, "text": memgpt_text[320:]}
    ]

    extractor = ResearchEntityExtractor()
    extracted = extractor.extract_entities(
        text=memgpt_text,
        title_hint="MemGPT: Towards LLMs as Operating Systems",
        pages=pages,
        doc_id="paper:test_memgpt_isolated"
    )

    service = get_graph_service()
    service.ingest_document(extracted)

    orchestrator = get_research_orchestrator()
    ans = orchestrator.answer_question(
        "What memory management architecture does MemGPT propose?",
        paper_id="paper:test_memgpt_isolated"
    )

    answer_text = ans["answer"]
    assert "Virtual Context" in answer_text or "MemGPT" in answer_text
    for cit in ans["citations"]:
        assert cit["paper_id"] == "paper:test_memgpt_isolated"


def test_switching_between_documents_isolates_qa():
    """Verify that switching between two uploaded papers maintains complete state and citation isolation."""
    extractor = ResearchEntityExtractor()
    service = get_graph_service()
    orchestrator = get_research_orchestrator()

    # Ingest Paper A: AlphaNet
    text_a = (
        "AlphaNet: Graph Attention for Traffic Control\n"
        "Author One, Author Two\n"
        "Abstract\n"
        "We introduce AlphaNet, a spatio-temporal graph attention network for traffic signal control."
    )
    doc_a = extractor.extract_entities(
        text=text_a,
        title_hint="AlphaNet: Graph Attention for Traffic Control",
        pages=[{"page": 1, "text": text_a}],
        doc_id="paper:test_switch_a"
    )
    service.ingest_document(doc_a)

    # Ingest Paper B: BetaNet
    text_b = (
        "BetaNet: Deep Reinforcement Learning for Quantum Routing\n"
        "Author Three, Author Four\n"
        "Abstract\n"
        "We introduce BetaNet, a quantum circuit routing protocol based on deep reinforcement learning."
    )
    doc_b = extractor.extract_entities(
        text=text_b,
        title_hint="BetaNet: Deep Reinforcement Learning for Quantum Routing",
        pages=[{"page": 1, "text": text_b}],
        doc_id="paper:test_switch_b"
    )
    service.ingest_document(doc_b)

    # Query Paper A
    ans_a = orchestrator.answer_question("What is the proposed system?", paper_id="paper:test_switch_a")
    assert "AlphaNet" in ans_a["answer"]
    assert "BetaNet" not in ans_a["answer"]
    for cit in ans_a["citations"]:
        assert cit["paper_id"] == "paper:test_switch_a"

    # Switch and Query Paper B
    ans_b = orchestrator.answer_question("What is the proposed system?", paper_id="paper:test_switch_b")
    assert "BetaNet" in ans_b["answer"]
    assert "AlphaNet" not in ans_b["answer"]
    for cit in ans_b["citations"]:
        assert cit["paper_id"] == "paper:test_switch_b"


def test_unsupported_questions_produce_no_invented_claims():
    """Verify that asking for limitations on a document with NO limitations does not invent claims."""
    extractor = ResearchEntityExtractor()
    service = get_graph_service()
    orchestrator = get_research_orchestrator()

    text_no_lim = (
        "PureMath: Foundations of Algebraic Logic\n"
        "Euler Gauss\n"
        "Abstract\n"
        "We present formal mathematical proofs of algebraic logic theorems."
    )
    doc = extractor.extract_entities(
        text=text_no_lim,
        title_hint="PureMath: Foundations of Algebraic Logic",
        pages=[{"page": 1, "text": text_no_lim}],
        doc_id="paper:test_pure_math"
    )
    service.ingest_document(doc)

    ans = orchestrator.answer_question(
        "What are the documented limitations and empirical failure modes?",
        paper_id="paper:test_pure_math"
    )
    assert (
        "Not stated in the uploaded document" in ans["answer"]
        or "No explicit limitations were reported" in ans["answer"]
    )


def test_offline_mode_engine_status_accuracy():
    """Verify that when running in offline mode, the answer footer reports In-Memory Knowledge Graph."""
    orchestrator = get_research_orchestrator()
    is_live = orchestrator.graph_service.is_using_live_neo4j()

    ans = orchestrator.answer_question(
        "How does memory work?",
        paper_id="paper:test_pure_math"
    )

    if not is_live:
        assert "In-Memory Knowledge Graph" in ans["answer"]
        assert "Neo4j AuraDB (Live Cypher Engine)" not in ans["answer"]
    else:
        assert "Neo4j AuraDB" in ans["answer"]
