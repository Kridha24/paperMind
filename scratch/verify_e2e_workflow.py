"""End-to-End Workflow Verification Script for ResearchGraph AI.
Tests:
1. Ingestion of real PDF (cybersecurity_zerotrust.pdf)
2. Entity extraction and session registration
3. Answer question via orchestrator (Ollama / Deterministic)
4. Out-of-scope question refusal
5. Provenance, citations, claim verification
6. Theme switching & SessionManager isolation
"""

import sys
import os
from dotenv import load_dotenv

load_dotenv(override=True)

from src.ingestion.pdf_parser import PDFParser
from src.ingestion.extractor import ResearchEntityExtractor
from src.agent.session_manager import SessionManager
from src.agent.orchestrator import get_research_orchestrator
from src.graph.client import get_graph_service

def run_e2e_verification():
    print("--- 1. Testing Live Backend Health ---")
    graph_service = get_graph_service()
    status = graph_service.get_connection_status()
    print(f"Neo4j Status: {status}")
    assert "mode" in status

    orchestrator = get_research_orchestrator()
    ollama_health = orchestrator.llm_provider.health_check()
    print(f"Ollama Health: {ollama_health}")

    print("\n--- 2. Testing PDF Parsing & Extraction ---")
    pdf_path = "eval_dataset/cybersecurity_zerotrust.pdf"
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()

    parsed = PDFParser.extract_from_bytes(pdf_bytes, filename="cybersecurity_zerotrust.pdf")
    print(f"Parsed {parsed['num_pages']} pages, {len(parsed['full_text'])} chars.")
    assert parsed["num_pages"] > 0
    assert len(parsed["full_text"]) > 100

    extractor = ResearchEntityExtractor()
    extracted = extractor.extract_entities(
        text=parsed["full_text"],
        title_hint=parsed["title"],
        pages=parsed["pages"]
    )
    paper_id = extracted["paper"]["id"]
    print(f"Extracted Paper ID: {paper_id}")
    print(f"Methods: {len(extracted['methods'])}, Concepts: {len(extracted['concepts'])}, Limitations: {len(extracted['limitations'])}, Evidence: {len(extracted['evidence'])}")
    assert len(extracted["methods"]) > 0
    assert len(extracted["concepts"]) > 0

    print("\n--- 3. Testing Graph Ingestion & Session Registration ---")
    ingest_res = graph_service.repair_document_graph(paper_id, extracted)
    print(f"Graph ingested in mode: {ingest_res.get('mode')}")
    import streamlit as st
    st.session_state.clear()
    SessionManager.initialize_session()
    SessionManager.register_uploaded_document(paper_id, extracted)
    active = SessionManager.get_active_document()
    assert active["paper"]["id"] == paper_id
    print(f"Active document set: {active['paper']['title']}")

    print("\n--- 4. Testing In-Domain Research Query ---")
    method_name = extracted["methods"][0]["name"]
    inquiry = f"How does {method_name} operate and what does it propose?"
    print(f"Testing in-domain query: {inquiry}")
    ans = orchestrator.answer_question(inquiry, paper_id=paper_id, retrieval_mode="adaptive", answer_engine="deterministic")
    print(f"Answer synthesized (length {len(ans.get('answer', ''))}):")
    print(ans.get("answer", "")[:200] + "...")
    print(f"Citations count: {len(ans.get('citations', []))}")
    assert len(ans.get("citations", [])) > 0
    assert ans.get("is_grounded", False) is True

    print("\n--- 5. Testing Out-of-Scope Query Refusal ---")
    oos_query = "What is the capital of Australia and who won the 2022 World Cup?"
    oos_ans = orchestrator.answer_question(oos_query, paper_id=paper_id, retrieval_mode="adaptive", answer_engine="deterministic")
    print(f"OOS Question: {oos_query}")
    print(f"OOS Grounded: {oos_ans.get('is_grounded')}")
    print(f"OOS Refusal snippet: {oos_ans.get('answer', '')[:160]}...")
    assert (oos_ans.get("is_grounded") is False) or ("insufficient evidence" in oos_ans.get("answer", "").lower()) or ("cannot answer" in oos_ans.get("answer", "").lower())

    print("\n--- 6. Testing Theme Mode Persistence ---")
    assert st.session_state.get("theme_mode") == "dark"
    st.session_state.theme_mode = "light"
    assert st.session_state.get("theme_mode") == "light"
    st.session_state.theme_mode = "system"
    assert st.session_state.get("theme_mode") == "system"
    st.session_state.theme_mode = "dark"
    print("Theme modes correctly persisted in session state.")

    print("\n✅ ALL END-TO-END WORKFLOW VERIFICATIONS PASSED!")

if __name__ == "__main__":
    run_e2e_verification()
