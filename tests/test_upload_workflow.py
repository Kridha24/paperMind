"""Unit tests for the upload-first research assistant workflow.
Tests PDF parsing, entity extraction, document ingestion, and error handling.
"""

import pytest
import fitz  # PyMuPDF
from src.ingestion.pdf_parser import PDFParser
from src.ingestion.extractor import ResearchEntityExtractor
from src.graph.client import get_graph_service
from src.graph.queries import get_query_manager
from src.agent.orchestrator import get_research_orchestrator


def _create_sample_pdf_bytes(title: str = "A Benchmark Study on Agentic Retrieval") -> bytes:
    """Helper to generate a valid in-memory PDF byte stream with text and multiple pages."""
    doc = fitz.open()
    # Page 1
    page1 = doc.new_page()
    page1.insert_text(
        (50, 72),
        f"{title}\n\n"
        "Alice Smith, Bob Jones\n"
        "Stanford University\n\n"
        "Abstract\n"
        "This paper presents a novel agentic retrieval method designed for long-context reasoning. "
        "We introduce a dual-index architecture that links contextual embeddings to hierarchical graphs. "
        "Our empirical results demonstrate significant improvements in multi-hop accuracy.\n\n"
        "1. Introduction\n"
        "Large language models struggle with unbounded conversational context. Current approaches rely on "
        "flat vector representations which fail to preserve associative linkages across documents."
    )
    # Page 2
    page2 = doc.new_page()
    page2.insert_text(
        (50, 72),
        "2. Proposed Architecture\n"
        "The proposed dual-index architecture maintains an active working memory and an external graph index. "
        "When an agent encounters novel entities, it propagates associative links using personalized diffusion.\n\n"
        "3. Limitations\n"
        "A primary limitation of this method is the quadratic computational scaling when constructing dense "
        "entity graphs over high-velocity observation streams."
    )
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_pdf_parser_valid_extraction():
    pdf_bytes = _create_sample_pdf_bytes("Novel Agent Memory Evaluation")
    parsed = PDFParser.extract_from_bytes(pdf_bytes, filename="test_paper.pdf")

    assert parsed["num_pages"] == 2
    assert "Novel Agent Memory Evaluation" in parsed["full_text"]
    assert len(parsed["pages"]) == 2
    assert parsed["pages"][0]["page"] == 1
    assert parsed["pages"][1]["page"] == 2


def test_pdf_parser_empty_or_invalid_pdf():
    # Corrupted bytes
    with pytest.raises(ValueError, match="Corrupted or invalid PDF file"):
        PDFParser.extract_from_bytes(b"not a valid pdf content", filename="bad.pdf")


def test_entity_extractor_with_pages():
    pdf_bytes = _create_sample_pdf_bytes("Adaptive Context Compression")
    parsed = PDFParser.extract_from_bytes(pdf_bytes, filename="adaptive_context.pdf")

    extractor = ResearchEntityExtractor()
    extracted = extractor.extract_entities(
        text=parsed["full_text"],
        title_hint=parsed["title"],
        pages=parsed["pages"]
    )

    assert "paper" in extracted
    assert "methods" in extracted
    assert "concepts" in extracted
    assert "limitations" in extracted
    assert "evidence" in extracted
    # Verify evidence has page numbers
    assert len(extracted["evidence"]) >= 1
    for ev in extracted["evidence"]:
        assert "page" in ev
        assert ev["page"] in (1, 2)


def test_document_ingestion_and_isolated_qa():
    pdf_bytes = _create_sample_pdf_bytes("Topological Graph Indexing for LLMs")
    parsed = PDFParser.extract_from_bytes(pdf_bytes, filename="topological_graph.pdf")

    extractor = ResearchEntityExtractor()
    extracted = extractor.extract_entities(
        text=parsed["full_text"],
        title_hint=parsed["title"],
        pages=parsed["pages"],
        doc_id="paper:test_topological_doc"
    )

    # Ingest document
    service = get_graph_service()
    res = service.ingest_document(extracted)
    assert res["status"] in ("success", "fallback")
    assert res["paper_id"] == "paper:test_topological_doc"

    # Verify query manager can retrieve it
    qm = get_query_manager()
    doc_papers = qm.get_all_papers(only_paper_ids=["paper:test_topological_doc"])
    assert len(doc_papers) == 1
    assert doc_papers[0]["id"] == "paper:test_topological_doc"

    # Verify summary generation
    summary = extractor.generate_initial_summary(extracted)
    assert "Research Summary:" in summary
    assert "Research Objective" in summary

    # Verify isolated Q&A
    orchestrator = get_research_orchestrator()
    ans = orchestrator.answer_question(
        "What architecture is proposed and what limitations are mentioned?",
        paper_id="paper:test_topological_doc"
    )
    assert ans["is_grounded"] is True
    assert len(ans["citations"]) >= 1
    assert ans["citations"][0]["paper_id"] == "paper:test_topological_doc" or ans["citations"][0]["paper"] != ""


def test_factual_extraction_no_fake_limitations_memgpt():
    """Verify MemGPT factual extraction identifies virtual context management and does NOT invent limitations."""
    memgpt_text = (
        "MemGPT: Towards LLMs as Operating Systems\n"
        "Charles Packer 1 Sarah Wooders 1 Kevin Lin 1 Vivian Fang 1 Shishir G. Patil 1 Ion Stoica 1 Joseph E. Gonzalez 1\n"
        "Abstract\n"
        "Large language models (LLMs) have revolutionized AI, but are constrained by limited context windows, "
        "hindering their utility in tasks like extended conversations and document analysis. To enable using context "
        "beyond limited context windows, we propose virtual context management, a technique inspired by hierarchical "
        "memory management in traditional operating systems (OSes) that provides the appearance of infinite context through virtual context.\n\n"
        "working_context.append('Birthday is February 7')\n"
        "System Alert: Memory Pressure\n"
    )
    pages = [
        {"page": 1, "text": memgpt_text[:350]},
        {"page": 2, "text": memgpt_text[350:]}
    ]

    extractor = ResearchEntityExtractor()
    extracted = extractor.extract_entities(
        text=memgpt_text,
        title_hint="MemGPT: Towards LLMs as Operating Systems",
        pages=pages,
        doc_id="paper:test_memgpt_doc"
    )

    # 1. Method verification
    assert len(extracted["methods"]) >= 1
    method_name = extracted["methods"][0]["name"]
    assert "Virtual Context" in method_name or "MemGPT" in method_name
    assert extracted["methods"][0]["evidence_status"] == "verified"
    assert "generic" not in extracted["methods"][0]["description"].lower()

    # 2. Concept verification
    concepts = [c["canonical_name"] for c in extracted["concepts"]]
    assert any("Context" in c or "Memory" in c for c in concepts)

    # 3. Limitations must NOT be fabricated
    assert extracted["limitations"] == []

    # 4. Citations verification via orchestrator
    service = get_graph_service()
    service.ingest_document(extracted)
    orchestrator = get_research_orchestrator()
    ans = orchestrator.answer_question(
        "What memory management architecture does MemGPT propose, and what are its limitations?",
        paper_id="paper:test_memgpt_doc"
    )
    assert "Virtual Context Management" in ans["answer"] or "MemGPT" in ans["answer"]
    assert "No explicit limitations were reported" in ans["answer"]
    assert "[Uploaded Document](Uploaded Document)" not in ans["answer"]


def test_factual_extraction_unrelated_pdf():
    """Verify general-purpose extraction on an unrelated research paper with real empirical limitations."""
    unrelated_text = (
        "Adaptive Topological Memory for Multi-Agent Collaboration\n"
        "Dr. Elena Vance, Marcus Thorne, Dr. Sanjay Patel\n"
        "MIT Computer Science & Artificial Intelligence Laboratory (CSAIL)\n"
        "Abstract\n"
        "Modern large language model agents require persistent memory mechanisms. "
        "The core architecture of ATM operates in three phases: sensory observation ingestion, topological clustering, and associative recall.\n\n"
        "2. Methodology\n"
        "Topological clustering applies Louvain community detection to group co-occurring entities.\n\n"
        "3. Empirical Limitations\n"
        "We identify two primary limitations in our framework:\n"
        "- Computational Overhead: Online re-clustering during high-throughput observation streams introduces latency spikes.\n"
        "- Cluster Drift: Long-duration runs without ground-truth anchors can experience topological distortion.\n"
    )
    pages = [
        {"page": 1, "text": unrelated_text[:300]},
        {"page": 2, "text": unrelated_text[300:]}
    ]

    extractor = ResearchEntityExtractor()
    extracted = extractor.extract_entities(
        text=unrelated_text,
        title_hint="Adaptive Topological Memory for Multi-Agent Collaboration",
        pages=pages,
        doc_id="paper:test_unrelated_atm"
    )

    # 1. Method verification
    assert len(extracted["methods"]) >= 1
    assert "ATM" in extracted["methods"][0]["name"] or "Adaptive Topological Memory" in extracted["methods"][0]["name"]

    # 2. Real limitations must be extracted when present
    assert len(extracted["limitations"]) == 2
    cats = [l["category"] for l in extracted["limitations"]]
    assert "Computational Overhead" in cats
    assert "Cluster Drift" in cats
    for lim in extracted["limitations"]:
        assert lim["page"] == 2
        assert lim["evidence_status"] == "verified"
