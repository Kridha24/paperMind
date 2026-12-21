"""
Regression and modernization test suite for ResearchGraph AI Layer 1-6 modernizations.
Tests PDF parsing enhancements, multi-column geometric sorting, scanned PDF detection,
SessionManager namespace isolation, dynamic query generation, and intent-driven answer synthesis.
"""

import pytest
import fitz
import streamlit as st
from src.ingestion.pdf_parser import PDFParser
from src.agent.session_manager import SessionManager
from src.agent.orchestrator import ResearchAgentOrchestrator, get_research_orchestrator
from src.graph.client import get_graph_service


def test_pdf_parser_rejects_empty_and_oversized():
    """Verify PDF parser rejects empty bytes and oversized files safely."""
    parser = PDFParser()
    
    with pytest.raises(ValueError, match="empty"):
        parser.extract_from_bytes(b"", "empty.pdf")
        
    dummy_large = b"0" * (51 * 1024 * 1024)
    with pytest.raises(ValueError, match=r"50MB"):
        parser.extract_from_bytes(dummy_large, "huge.pdf")


def test_pdf_parser_multi_column_sorting():
    """Verify geometric sorting orders left column before right column across pages."""
    doc = fitz.open()
    page = doc.new_page(width=600, height=800)
    
    # Insert right column block first in document order with multi-line paragraphs
    page.insert_textbox(
        fitz.Rect(350, 100, 550, 300),
        "Right Col Line 1\nRight Col Line 2\nRight Col Line 3\nRight Col Line 4"
    )
    # Insert left column block second
    page.insert_textbox(
        fitz.Rect(50, 100, 250, 300),
        "Left Col Line 1\nLeft Col Line 2\nLeft Col Line 3\nLeft Col Line 4"
    )
    
    pdf_bytes = doc.tobytes()
    doc.close()
    
    parser = PDFParser()
    parsed = parser.extract_from_bytes(pdf_bytes, "multicolumn_test.pdf")
    
    assert len(parsed["pages"]) == 1
    page_text = parsed["pages"][0]["text"]
    
    # Left column must appear before right column in parsed text
    left_idx = page_text.find("Left Col Line 1")
    right_idx = page_text.find("Right Col Line 1")
    assert left_idx != -1 and right_idx != -1
    assert left_idx < right_idx


def test_pdf_parser_detects_scanned_image_only_pdf():
    """Verify scanned / image-only PDFs with zero extractable text are rejected with informative errors."""
    doc = fitz.open()
    page = doc.new_page(width=400, height=400)
    
    # Create a tiny 1x1 pixmap image
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 10, 10), 0)
    page.insert_image(fitz.Rect(50, 50, 150, 150), pixmap=pix)
    
    pdf_bytes = doc.tobytes()
    doc.close()
    
    parser = PDFParser()
    with pytest.raises(ValueError, match="Scanned or image-only PDF detected"):
        parser.extract_from_bytes(pdf_bytes, "scanned_doc.pdf")


def test_session_manager_namespace_isolation():
    """Verify SessionManager manages document namespaces and switches cleanly."""
    SessionManager.reset_session()
    
    assert st.session_state.active_paper_id is None
    assert st.session_state.uploaded_documents == {}
    assert st.session_state.session_query_log == []
    
    # Register doc 1
    doc1 = {
        "doc_id": "paper:agentic_rag",
        "title": "Agentic GraphRAG",
        "methods": [{"name": "Dynamic Routing"}],
        "concepts": [{"canonical_name": "Provenance"}],
        "limitations": [{"description": "High latency"}]
    }
    SessionManager.register_uploaded_document("paper:agentic_rag", doc1)
    assert st.session_state.active_paper_id == "paper:agentic_rag"
    assert "paper:agentic_rag" in st.session_state.uploaded_documents
    
    # Record interaction for doc 1
    SessionManager.record_query_interaction("paper:agentic_rag", "What is dynamic routing?", {
        "answer": "Dynamic routing retrieves...",
        "citations": [{"page": 1}],
        "is_grounded": True
    })
    doc1_history = SessionManager.get_document_history("paper:agentic_rag")
    assert len(doc1_history) == 1
    assert doc1_history[0]["question"] == "What is dynamic routing?"
    
    # Register doc 2
    doc2 = {
        "doc_id": "paper:sparse_attention",
        "title": "Sparse Attention Transformer",
        "methods": [{"name": "Block Sparse Attention"}],
        "concepts": [{"canonical_name": "Attention Mask"}],
        "limitations": []
    }
    SessionManager.register_uploaded_document("paper:sparse_attention", doc2)
    assert st.session_state.active_paper_id == "paper:sparse_attention"
    assert len(st.session_state.uploaded_documents) == 2
    
    # Doc 2 history must be empty and isolated from doc 1
    doc2_history = SessionManager.get_document_history("paper:sparse_attention")
    assert len(doc2_history) == 0
    
    # Switch back to doc 1
    SessionManager.set_active_document("paper:agentic_rag")
    assert st.session_state.active_paper_id == "paper:agentic_rag"
    assert len(SessionManager.get_document_history("paper:agentic_rag")) == 1


def test_session_manager_dynamic_suggested_queries():
    """Verify suggested questions are generated from the active document without MemGPT bias."""
    doc_custom = {
        "doc_id": "paper:quantum_crypto",
        "title": "Post-Quantum Lattice Cryptography",
        "methods": [{"name": "Lattice Key Exchange"}],
        "concepts": [{"canonical_name": "Ring-LWE"}, {"canonical_name": "Error Distribution"}],
        "limitations": [{"category": "Key Size", "description": "Large public key footprint"}]
    }
    
    queries = SessionManager.generate_dynamic_suggested_queries(doc_custom)
    
    assert len(queries) >= 3
    query_text = " ".join([q["query"] for q in queries]).lower()
    
    # Must contain active document elements
    assert "lattice" in query_text or "post-quantum" in query_text
    # Must NOT contain hardcoded MemGPT topics
    assert "memgpt" not in query_text
    assert "virtual context" not in query_text
    assert "memory pressure" not in query_text


def test_orchestrator_intent_driven_answers():
    """Verify orchestrator tailors answer headings directly to query intent."""
    service = get_graph_service()
    doc_id = "paper:intent_test_doc"
    
    doc_payload = {
        "doc_id": doc_id,
        "paper": {
            "id": doc_id,
            "title": "Hierarchical Graph Attention for Protein Folding",
            "authors": ["Dr. Smith"],
            "year": 2025,
            "total_pages": 4,
            "evidence_count": 2
        },
        "methods": [{
            "id": "method:hierarchical_gat",
            "name": "Hierarchical GAT",
            "description": "Constructs multi-resolution residue attention graphs for accurate 3D folding.",
            "evidence_status": "verified"
        }],
        "concepts": [
            {"canonical_name": "Residue Graph", "description": "Node representation of amino acid positions."},
            {"canonical_name": "Attention Mechanism", "description": "Edge weighting mechanism."}
        ],
        "limitations": [{
            "id": "lim:res_limit",
            "category": "Resolution Constraint",
            "description": "Struggles with disordered flexible loops larger than 40 residues.",
            "page": 3,
            "passage": "Model accuracy drops on disordered flexible loops larger than 40 residues."
        }],
        "evidence": [{
            "id": "ev:1",
            "paper_id": doc_id,
            "passage": "Hierarchical GAT achieves 92.4% GDT-TS on standard CASP15 targets. The method processes residue graphs efficiently.",
            "page": 2,
            "section": "Evaluation and Results",
            "url": "https://example.org/casp15"
        }]
    }
    
    service.ingest_document(doc_payload)
    orchestrator = get_research_orchestrator()
    
    # 1. Limitation query -> Direct limitation heading
    ans_lim = orchestrator.answer_question("What are the limitations and constraints of this approach?", paper_id=doc_id)
    assert "Documented Limitations & Failure Modes" in ans_lim["answer"]
    assert "Resolution Constraint" in ans_lim["answer"]
    assert "disordered flexible loops" in ans_lim["answer"]
    
    # 2. Evaluation query -> Direct evaluation heading
    ans_eval = orchestrator.answer_question("What were the benchmark evaluation results and accuracy?", paper_id=doc_id)
    assert "Empirical Evaluation & Experimental Findings" in ans_eval["answer"]
    assert "CASP15" in ans_eval["answer"] or "92.4%" in ans_eval["answer"]
    
    # 3. Architecture query -> Architecture & mechanisms
    ans_arch = orchestrator.answer_question("How does the architecture work?", paper_id=doc_id)
    assert "Architecture & Operational Mechanisms: Hierarchical GAT" in ans_arch["answer"]
    assert "Residue Graph" in ans_arch["answer"]
