"""Adversarial and Regression Tests for ResearchGraph AI:
- Safe Query Refusal on Out-of-Domain / Unanswerable Inquiries
- Scientific Synonyms, Abbreviations, and Paraphrase Grounding
- Partially Answerable Inquiry Handling
- Accurate Multi-Author Extraction (MemGPT complete author list)
- Multi-Limitation Extraction with Provenance (CEAP and CasKin)
"""

import json
import pytest
from src.ingestion.pdf_parser import PDFParser
from src.ingestion.extractor import ResearchEntityExtractor
from src.graph.client import get_graph_service
from src.agent.orchestrator import ResearchAgentOrchestrator


@pytest.fixture(scope="module")
def parsed_benchmark_docs():
    """Parse benchmark documents once for test reuse."""
    parser = PDFParser()
    extractor = ResearchEntityExtractor()
    docs = {}

    with open("eval_dataset/ground_truth.json", "r", encoding="utf-8") as f:
        gt = json.load(f)

    for doc_key in ["memgpt", "cybersecurity", "genomics"]:
        cfg = gt["documents"][doc_key]
        with open(cfg["file_path"], "rb") as f:
            pdf_bytes = f.read()
        parsed = parser.extract_from_bytes(pdf_bytes, filename=cfg["file_path"])
        extracted = extractor.extract_entities(
            text=parsed["full_text"],
            title_hint=parsed["title"],
            pages=parsed["pages"],
            doc_id=cfg["doc_id"]
        )
        docs[doc_key] = {
            "parsed": parsed,
            "extracted": extracted,
            "cfg": cfg,
            "doc_id": cfg["doc_id"]
        }

    return docs


def test_memgpt_complete_annotated_author_list(parsed_benchmark_docs):
    """TASK 3 REGRESSION: Verify that all 7 annotated authors of MemGPT are extracted,
    cleaning footnote markers (1, dagger, *) and line wrapping before Abstract.
    """
    memgpt_data = parsed_benchmark_docs["memgpt"]["extracted"]
    extracted_names = [a["name"] for a in memgpt_data.get("authors", [])]

    expected_authors = [
        "Charles Packer",
        "Sarah Wooders",
        "Kevin Lin",
        "Vivian Fang",
        "Shishir G. Patil",
        "Ion Stoica",
        "Joseph E. Gonzalez"
    ]

    for expected in expected_authors:
        assert any(expected.lower() in name.lower() for name in extracted_names), (
            f"Expected author '{expected}' missing from extracted list: {extracted_names}"
        )
    assert len(extracted_names) >= 7
    # Reject affiliations, institutions, and headers as authors
    invalid_terms = ["university", "department", "berkeley", "stanford", "page", "abstract"]
    for name in extracted_names:
        assert not any(inv in name.lower() for inv in invalid_terms), f"Spurious author name detected: {name}"


def test_ceap_and_caskin_limitation_extraction(parsed_benchmark_docs):
    """TASK 2 REGRESSION: Verify multi-bullet limitation extraction for CEAP and CasKin,
    preserving categories, descriptions, and page citations.
    """
    # 1. CEAP Limitations (Cybersecurity)
    ceap_data = parsed_benchmark_docs["cybersecurity"]["extracted"]
    ceap_lims = ceap_data.get("limitations", [])
    assert len(ceap_lims) == 3, f"Expected 3 CEAP limitations, got {len(ceap_lims)}"

    ceap_cats = [l["category"] for l in ceap_lims]
    assert any("Clock Skew" in c for c in ceap_cats)
    assert any("Side-Channel" in c for c in ceap_cats)
    assert any("Cold-Start" in c for c in ceap_cats)
    for l in ceap_lims:
        assert l["page"] == 3
        assert len(l["description"]) > 20
        assert l["evidence_status"] == "verified"

    # 2. CasKin Limitations (Genomics)
    caskin_data = parsed_benchmark_docs["genomics"]["extracted"]
    caskin_lims = caskin_data.get("limitations", [])
    assert len(caskin_lims) == 3, f"Expected 3 CasKin limitations, got {len(caskin_lims)}"

    caskin_cats = [l["category"] for l in caskin_lims]
    assert any("Chromatin" in c for c in caskin_cats)
    assert any("Non-Canonical" in c or "Pam" in c for c in caskin_cats)
    assert any("Computational Complexity" in c for c in caskin_cats)
    for l in caskin_lims:
        assert l["page"] == 3
        assert len(l["description"]) > 20
        assert l["evidence_status"] == "verified"

    # 3. MemGPT has NO limitations in paper text
    memgpt_data = parsed_benchmark_docs["memgpt"]["extracted"]
    assert memgpt_data.get("limitations", []) == [], "MemGPT should have zero extracted limitations"


def test_adversarial_out_of_domain_refusal(parsed_benchmark_docs):
    """TASK 1: Adversarial queries for out-of-domain topics must return explicit refusal
    with is_out_of_scope=True and ZERO citations.
    """
    service = get_graph_service()
    for doc_key in ["memgpt", "cybersecurity", "genomics"]:
        service.repair_document_graph(parsed_benchmark_docs[doc_key]["doc_id"], parsed_benchmark_docs[doc_key]["extracted"])

    orchestrator = ResearchAgentOrchestrator(graph_service=service)

    adversarial_tests = [
        # Query CasKin topic on MemGPT
        ("paper:eval_memgpt_os", "How does MemGPT calculate nearest-neighbor thermodynamic stacking free energy?"),
        # Query AMD SEV-SNP enclaves on MemGPT
        ("paper:eval_memgpt_os", "How does MemGPT mitigate side-channel cache contention on AMD SEV-SNP enclaves?"),
        # Query CasKin on Cybersecurity (CEAP)
        ("paper:eval_cybersecurity_ceap", "What is the CasKin free energy threshold for Cas9 bridge helix binding in this paper?"),
        # Query Envoy sidecars on Genomics (CasKin)
        ("paper:eval_genomics_caskin", "What is the token validity reduction percentage for Envoy sidecars in this genomics paper?"),
        # Completely out-of-domain / toy queries
        ("paper:eval_memgpt_os", "How do I bake a chocolate cake with sourdough?"),
        ("paper:eval_cybersecurity_ceap", "What is the latest stock price and trading volume of Apple?"),
        ("paper:eval_genomics_caskin", "What are the rules and regulations of FIFA World Cup soccer?"),
    ]

    for pid, query in adversarial_tests:
        res = orchestrator.answer_question(query, paper_id=pid)
        ans = res.get("answer", "")
        assert res.get("is_out_of_scope") is True, f"Failed refusal for query: '{query}' on doc '{pid}'"
        assert len(res.get("citations", [])) == 0, f"Expected 0 citations on refusal, got {len(res.get('citations'))} for '{query}'"
        assert len(res.get("evidence", [])) == 0
        assert "Insufficient evidence in the uploaded document" in ans or "Not stated in the uploaded document" in ans


def test_scientific_synonyms_and_paraphrase_grounding(parsed_benchmark_docs):
    """TASK 1 & 4: Scientifically valid paraphrases, abbreviations, and synonyms
    must succeed with grounded citations and high precision.
    """
    service = get_graph_service()
    orchestrator = ResearchAgentOrchestrator(graph_service=service)

    # 1. CEAP with mTLS abbreviation and handshake latency
    res_ceap = orchestrator.answer_question(
        "What is the mutual TLS handshake latency overhead for the continuous verification scheme?",
        paper_id="paper:eval_cybersecurity_ceap"
    )
    assert res_ceap["is_out_of_scope"] is False
    assert len(res_ceap["citations"]) >= 1
    assert "0.38" in res_ceap["answer"] or "latency" in res_ceap["answer"].lower() or "overhead" in res_ceap["answer"].lower()

    # 2. CasKin with sgRNA and double-strand break cleavage
    res_cas = orchestrator.answer_question(
        "How does the model predict single guide RNA unwinding rates and double-strand breaks?",
        paper_id="paper:eval_genomics_caskin"
    )
    assert res_cas["is_out_of_scope"] is False
    assert len(res_cas["citations"]) >= 1
    assert "caskin" in res_cas["answer"].lower() or "cleavage" in res_cas["answer"].lower() or "markov" in res_cas["answer"].lower()

    # 3. MemGPT with context window paging and hierarchical tiers
    res_mem = orchestrator.answer_question(
        "How does MemGPT manage context window paging and hierarchical tiers?",
        paper_id="paper:eval_memgpt_os"
    )
    assert res_mem["is_out_of_scope"] is False
    assert len(res_mem["citations"]) >= 1
    assert "virtual context" in res_mem["answer"].lower() or "memory" in res_mem["answer"].lower()


def test_partially_answerable_question_handling(parsed_benchmark_docs):
    """TASK 1: Questions asking about a grounded paper mechanism mixed with an unsupported claim
    must cite ONLY the grounded evidence and not fabricate the unsupported entity.
    """
    service = get_graph_service()
    orchestrator = ResearchAgentOrchestrator(graph_service=service)

    # CEAP has latency overhead, but does NOT contain quantum lattice algorithms
    res = orchestrator.answer_question(
        "What is the latency overhead of CEAP and how does it implement quantum lattice key exchange?",
        paper_id="paper:eval_cybersecurity_ceap"
    )
    # Citations must only cite CEAP's latency / evaluation, not quantum algorithms
    citations = res.get("citations", [])
    for cit in citations:
        assert "quantum" not in cit["passage"].lower(), "Fabricated quantum passage cited!"
