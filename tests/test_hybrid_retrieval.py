"""Automated Test Suite for Phase 8 Hybrid GraphRAG Retrieval:
- Local Embedding Provider verification (384-d, L2 normalized, idempotent)
- In-memory vector similarity search with document isolation
- Hybrid candidate fusion and ranking
- Mode comparison (hybrid vs. lexical_only vs. vector_only)
- Paraphrase grounding and adversarial refusal preservation
"""

import json
import pytest
import numpy as np

from src.agent.embeddings import get_embedding_provider, DeterministicSemanticProjector
from src.ingestion.pdf_parser import PDFParser
from src.ingestion.extractor import ResearchEntityExtractor
from src.graph.client import get_graph_service
from src.agent.orchestrator import ResearchAgentOrchestrator


def test_embedding_provider_properties_and_normalization():
    """Verify provider dimensions, L2 normalization, and deterministic reproducibility."""
    provider = get_embedding_provider("hash")
    assert provider.dimension == 384
    assert provider.normalize is True
    assert provider.model_name == "local-hash-projector-384"
    assert provider.memory_requirement_mb < 5.0
    assert provider.is_pretrained is False

    t1 = "Virtual context management enables hierarchical paging between RAM and disk."
    t2 = "Virtual context management enables hierarchical paging between RAM and disk."
    t3 = "Continuous ephemeral attestation with hardware enclave measurements."
    t4 = "How to bake a chocolate sourdough cake."

    v1 = provider.embed_text(t1)
    v2 = provider.embed_text(t2)
    v3 = provider.embed_text(t3)
    v4 = provider.embed_text(t4)

    # Dimensionality
    assert len(v1) == 384
    # Determinism
    assert v1 == v2

    # L2 unit norm
    norm1 = np.linalg.norm(np.array(v1))
    assert abs(norm1 - 1.0) < 1e-4

    # Semantic similarity: related systems/AI vs security vs unrelated
    sim_ident = provider.similarity(v1, v2)
    sim_cross_domain = provider.similarity(v1, v3)
    sim_unrelated = provider.similarity(v1, v4)

    assert sim_ident > 0.99
    assert sim_cross_domain < sim_ident
    assert sim_unrelated < 0.35


def test_pretrained_embedding_providers():
    """Verify pretrained models (BGE-small and all-MiniLM) load via FastEmbed with 384-d L2 unit norm."""
    bge_provider = get_embedding_provider("bge-small")
    assert bge_provider.dimension == 384
    assert bge_provider.is_pretrained is True
    assert bge_provider.normalize is True
    assert "bge" in bge_provider.model_name.lower()

    minilm_provider = get_embedding_provider("all-minilm")
    assert minilm_provider.dimension == 384
    assert minilm_provider.is_pretrained is True
    assert minilm_provider.normalize is True
    assert "minilm" in minilm_provider.model_name.lower()

    # Test BGE semantic discrimination
    t_sys1 = "Hierarchical memory virtualization with paging to secondary storage."
    t_sys2 = "Swapping inactive memory blocks between RAM and disk tiers."
    t_unrelated = "Strawberry cheesecake baking instructions and kitchen utensils."

    v_bge1 = bge_provider.embed_text(t_sys1)
    v_bge2 = bge_provider.embed_text(t_sys2)
    v_bge3 = bge_provider.embed_text(t_unrelated)

    norm_bge = np.linalg.norm(np.array(v_bge1))
    assert abs(norm_bge - 1.0) < 1e-3

    sim_synonym = bge_provider.similarity(v_bge1, v_bge2)
    sim_unrel = bge_provider.similarity(v_bge1, v_bge3)
    # Pretrained BGE recognizes conceptual equivalence of memory paging and swapping with clear margin
    assert sim_synonym > 0.65
    assert sim_synonym - sim_unrel > 0.20
    assert sim_unrel < 0.55

    # Test all-MiniLM semantic discrimination
    v_m1 = minilm_provider.embed_text(t_sys1)
    v_m2 = minilm_provider.embed_text(t_sys2)
    v_m3 = minilm_provider.embed_text(t_unrelated)
    assert minilm_provider.similarity(v_m1, v_m2) > 0.50
    assert minilm_provider.similarity(v_m1, v_m3) < 0.15


def test_chunk_id_idempotence():
    """Verify chunk IDs are stable, reproducible, and document-scoped."""
    provider = get_embedding_provider()
    cid1 = provider.generate_chunk_id("paper:test_doc", "p1_1", "Some research passage text")
    cid2 = provider.generate_chunk_id("paper:test_doc", "p1_1", "Some research passage text")
    cid3 = provider.generate_chunk_id("paper:other_doc", "p1_1", "Some research passage text")

    assert cid1 == cid2
    assert cid1 != cid3
    assert cid1.startswith("chunk:paper:test_doc:p1_1:")


def test_in_memory_vector_search_document_scoping():
    """Verify in-memory vector search enforces paper_id scoping."""
    service = get_graph_service()
    provider = get_embedding_provider()

    doc_a = {
        "paper": {"id": "paper:doc_a", "title": "Paper A", "publication_year": 2024, "url": "doc_a", "abstract_summary": "Doc A"},
        "authors": [{"name": "Author A"}],
        "methods": [{"name": "Method A", "description": "Method A"}],
        "concepts": [{"canonical_name": "Concept A", "description": "Concept A"}],
        "limitations": [],
        "evidence": [
            {
                "id": "evidence:a_1",
                "section": "Architecture",
                "page": 1,
                "passage": "Hierarchical virtual memory management with paging between tiers.",
                "embedding": provider.embed_text("Hierarchical virtual memory management with paging between tiers."),
                "source_url": "doc_a"
            }
        ]
    }

    doc_b = {
        "paper": {"id": "paper:doc_b", "title": "Paper B", "publication_year": 2024, "url": "doc_b", "abstract_summary": "Doc B"},
        "authors": [{"name": "Author B"}],
        "methods": [{"name": "Method B", "description": "Method B"}],
        "concepts": [{"canonical_name": "Concept B", "description": "Concept B"}],
        "limitations": [],
        "evidence": [
            {
                "id": "evidence:b_1",
                "section": "Architecture",
                "page": 1,
                "passage": "Continuous ephemeral attestation with TEE enclave verification.",
                "embedding": provider.embed_text("Continuous ephemeral attestation with TEE enclave verification."),
                "source_url": "doc_b"
            }
        ]
    }

    service.in_memory_client.ingest_document(doc_a)
    service.in_memory_client.ingest_document(doc_b)

    q_vec = provider.embed_text("How does virtual memory paging work?")

    # Scoped to Doc A
    results_a = service.in_memory_client.search_evidence_vectors(q_vec, paper_id="paper:doc_a")
    assert len(results_a) == 1
    assert results_a[0]["paper_id"] == "paper:doc_a"
    assert "virtual memory" in results_a[0]["passage"].lower()

    # Scoped to Doc B
    results_b = service.in_memory_client.search_evidence_vectors(q_vec, paper_id="paper:doc_b")
    assert len(results_b) == 1
    assert results_b[0]["paper_id"] == "paper:doc_b"
    assert "attestation" in results_b[0]["passage"].lower()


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


def test_hybrid_retrieval_modes(parsed_benchmark_docs):
    """Verify orchestrator supports hybrid, lexical_only, and vector_only modes."""
    service = get_graph_service()
    service.repair_document_graph(
        parsed_benchmark_docs["memgpt"]["doc_id"], parsed_benchmark_docs["memgpt"]["extracted"]
    )
    orchestrator = ResearchAgentOrchestrator(graph_service=service)

    q = "How does the virtual context management architecture work in MemGPT?"
    doc_id = "paper:eval_memgpt_os"

    # Hybrid
    res_hybrid = orchestrator.answer_question(q, paper_id=doc_id, retrieval_mode="hybrid")
    assert res_hybrid.get("is_out_of_scope") is False
    assert len(res_hybrid.get("citations", [])) > 0

    # Lexical only
    res_lex = orchestrator.answer_question(q, paper_id=doc_id, retrieval_mode="lexical_only")
    assert res_lex.get("is_out_of_scope") is False

    # Vector only
    res_vec = orchestrator.answer_question(q, paper_id=doc_id, retrieval_mode="vector_only")
    assert res_vec.get("is_out_of_scope") is False


def test_paraphrase_grounding_and_adversarial_refusal(parsed_benchmark_docs):
    """Verify semantic paraphrases are answered while adversarial queries are refused."""
    service = get_graph_service()
    service.repair_document_graph(
        parsed_benchmark_docs["memgpt"]["doc_id"], parsed_benchmark_docs["memgpt"]["extracted"]
    )
    orchestrator = ResearchAgentOrchestrator(graph_service=service)

    # Semantic paraphrase without exact title words
    para_q = "How does the system page memory between physical storage tiers when context overflows?"
    para_res = orchestrator.answer_question(para_q, paper_id="paper:eval_memgpt_os", retrieval_mode="hybrid")
    assert para_res.get("is_out_of_scope") is False
    assert len(para_res.get("citations", [])) > 0
    assert "virtual context" in para_res.get("answer", "").lower() or "paging" in para_res.get("answer", "").lower()

    # Adversarial out-of-domain query
    adv_q = "What is the secret recipe for strawberry cheesecake?"
    adv_res = orchestrator.answer_question(adv_q, paper_id="paper:eval_memgpt_os", retrieval_mode="hybrid")
    assert adv_res.get("is_out_of_scope") is True
    assert len(adv_res.get("citations", [])) == 0


def test_pretrained_hybrid_vs_lexical_grounding_and_isolation(parsed_benchmark_docs):
    """Verify pretrained hybrid retrieval answers authentic paper paraphrases and enforces cross-doc isolation."""
    service = get_graph_service()
    service.repair_document_graph(
        parsed_benchmark_docs["memgpt"]["doc_id"], parsed_benchmark_docs["memgpt"]["extracted"]
    )
    bge_provider = get_embedding_provider("bge-small")
    orchestrator = ResearchAgentOrchestrator(graph_service=service, embedding_provider=bge_provider)

    # Conceptual paraphrase on authentic MemGPT paper
    para_q = "How does the system swap information between physical RAM and disk storage when token limits are reached?"
    res = orchestrator.answer_question(para_q, paper_id="paper:eval_memgpt_os", retrieval_mode="hybrid")
    assert res.get("is_out_of_scope") is False
    assert len(res.get("citations", [])) > 0
    # Every citation must be strictly scoped to paper:eval_memgpt_os
    for cit in res.get("citations", []):
        assert cit["paper_id"] == "paper:eval_memgpt_os"

    # Adversarial in-domain technical distractor (AMD SEV-SNP enclaves not in MemGPT)
    adv_q = "How does MemGPT mitigate side-channel cache contention on AMD SEV-SNP enclaves?"
    adv_res = orchestrator.answer_question(adv_q, paper_id="paper:eval_memgpt_os", retrieval_mode="hybrid")
    assert adv_res.get("is_out_of_scope") is True
    assert len(adv_res.get("citations", [])) == 0


def test_threshold_calibration_and_provider_properties():
    """Verify calibrated similarity thresholds across hash and pretrained providers."""
    hash_p = get_embedding_provider("hash")
    bge_p = get_embedding_provider("bge-small")
    minilm_p = get_embedding_provider("all-minilm")

    assert hash_p.relevance_threshold < hash_p.high_confidence_threshold
    assert bge_p.relevance_threshold < bge_p.high_confidence_threshold
    assert minilm_p.relevance_threshold < minilm_p.high_confidence_threshold

    # BGE has higher baseline cosine similarity requiring higher calibrated threshold
    assert bge_p.high_confidence_threshold >= 0.75
    assert hash_p.high_confidence_threshold <= 0.60
    assert minilm_p.high_confidence_threshold <= 0.65

