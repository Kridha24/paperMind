"""Comprehensive Evaluation Suite: Pretrained vs. Hashing vs. Lexical Retrieval.
Compares:
1. Lexical-Only Baseline
2. Hash-Vector (DeterministicHashProjector, 384-d feature hashing)
3. Hash-Hybrid (DeterministicHashProjector + Lexical + Graph)
4. Pretrained-Vector (BAAI/bge-small-en-v1.5, 384-d dense ONNX)
5. Pretrained-Vector (all-MiniLM-L6-v2, 384-d dense ONNX)
6. Pretrained-Hybrid (BAAI/bge-small-en-v1.5 + Lexical + Graph)

Evaluates on 4 documents (2 authentic research papers + 2 synthetic fixtures):
- MemGPT: Towards LLMs as Operating Systems (Authentic, 13 pages)
- Adaptive Topological Memory for Multi-Agent Collaboration (Authentic, 2 pages)
- Continuous Ephemeral Attestation Protocol (Synthetic, 3 pages)
- CasKin CRISPR-Cas9 Kinetic Predictor (Synthetic, 3 pages)

Evaluates exact keywords, unseen paraphrases, technical abbreviations,
honest absence, cross-domain negatives, partial-answer queries, and document isolation.
"""

import json
import logging
import os
import resource
import sys
import time
from typing import Dict, Any, List

from src.ingestion.pdf_parser import PDFParser
from src.ingestion.extractor import ResearchEntityExtractor
from src.graph.client import get_graph_service
from src.agent.orchestrator import ResearchAgentOrchestrator
from src.agent.embeddings import (
    get_embedding_provider,
    DeterministicHashProjector,
    FastEmbedEmbeddingProvider
)

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def get_memory_mb() -> float:
    """Return max RSS memory in MB."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


# ---------------------------------------------------------
# Expanded Benchmark Query Set (Authentic + Synthetic)
# ---------------------------------------------------------
EVALUATION_QUERIES = [
    # === MEMGPT (Authentic Research Paper, 13 pages) ===
    {
        "id": "memgpt_exact_keyword",
        "doc_id": "paper:eval_memgpt_os",
        "doc_title": "MemGPT",
        "paper_type": "authentic",
        "category": "exact_keyword",
        "question": "How does the virtual context management architecture work in MemGPT?",
        "expected_terms": ["virtual context", "memory", "paging", "tier"],
        "should_refuse": False,
    },
    {
        "id": "memgpt_unseen_paraphrase",
        "doc_id": "paper:eval_memgpt_os",
        "doc_title": "MemGPT",
        "paper_type": "authentic",
        "category": "unseen_paraphrase",
        "question": "How does the OS-inspired hierarchical memory system swap information between physical RAM and disk storage when the token capacity is exceeded?",
        "expected_terms": ["virtual context", "paging", "memory", "storage tiers"],
        "should_refuse": False,
    },
    {
        "id": "memgpt_honest_absence",
        "doc_id": "paper:eval_memgpt_os",
        "doc_title": "MemGPT",
        "paper_type": "authentic",
        "category": "honest_absence",
        "question": "What are the explicit documented limitations of MemGPT in this paper?",
        "expected_terms": ["no explicit limitations", "insufficient evidence", "not stated in the uploaded document"],
        "should_refuse": False,
    },
    {
        "id": "memgpt_cross_negative",
        "doc_id": "paper:eval_memgpt_os",
        "doc_title": "MemGPT",
        "paper_type": "authentic",
        "category": "cross_domain_negative",
        "question": "How does MemGPT mitigate side-channel cache contention on AMD SEV-SNP enclaves?",
        "expected_terms": ["insufficient evidence", "not stated in the uploaded document"],
        "should_refuse": True,
    },
    {
        "id": "memgpt_partial_answer",
        "doc_id": "paper:eval_memgpt_os",
        "doc_title": "MemGPT",
        "paper_type": "authentic",
        "category": "partial_answer",
        "question": "Does MemGPT use virtual context management to reduce datacenter electrical cooling costs?",
        "expected_terms": ["virtual context"],
        "should_refuse": False,
    },
    {
        "id": "memgpt_out_of_domain",
        "doc_id": "paper:eval_memgpt_os",
        "doc_title": "MemGPT",
        "paper_type": "authentic",
        "category": "out_of_domain",
        "question": "How do I bake a chocolate sourdough cake with vanilla frosting?",
        "expected_terms": ["insufficient evidence"],
        "should_refuse": True,
    },

    # === ATM (Adaptive Topological Memory - Authentic Research Paper, 2 pages) ===
    {
        "id": "atm_exact_keyword",
        "doc_id": "paper:eval_atm_memory",
        "doc_title": "ATM",
        "paper_type": "authentic",
        "category": "exact_keyword",
        "question": "How does Adaptive Topological Memory use Louvain community detection for topological clustering?",
        "expected_terms": ["louvain", "clustering", "community", "episodic", "topology"],
        "should_refuse": False,
    },
    {
        "id": "atm_unseen_paraphrase",
        "doc_id": "paper:eval_atm_memory",
        "doc_title": "ATM",
        "paper_type": "authentic",
        "category": "unseen_paraphrase",
        "question": "How does associative recall traverse the graph to retrieve episodic agent observations using random walks?",
        "expected_terms": ["associative recall", "random walk", "personalized", "2-hop", "recall"],
        "should_refuse": False,
    },
    {
        "id": "atm_abbreviation",
        "doc_id": "paper:eval_atm_memory",
        "doc_title": "ATM",
        "paper_type": "authentic",
        "category": "abbreviation",
        "question": "What are the three core methodology phases of ATM for persistent agent storage?",
        "expected_terms": ["sensory observation", "topological clustering", "associative recall", "phases"],
        "should_refuse": False,
    },
    {
        "id": "atm_limitations",
        "doc_id": "paper:eval_atm_memory",
        "doc_title": "ATM",
        "paper_type": "authentic",
        "category": "limitations",
        "question": "What are the empirical limitations regarding computational overhead and cluster drift identified in ATM?",
        "expected_terms": ["computational overhead", "cluster drift", "re-clustering", "fragmentation"],
        "should_refuse": False,
    },
    {
        "id": "atm_cross_negative",
        "doc_id": "paper:eval_atm_memory",
        "doc_title": "ATM",
        "paper_type": "authentic",
        "category": "cross_domain_negative",
        "question": "What is the Cas9 cleavage activation rate modeled in this topological memory paper?",
        "expected_terms": ["insufficient evidence", "not stated in the uploaded document"],
        "should_refuse": True,
    },

    # === CEAP (Continuous Ephemeral Attestation Protocol - Synthetic, 3 pages) ===
    {
        "id": "ceap_exact_keyword",
        "doc_id": "paper:eval_cybersecurity_ceap",
        "doc_title": "CEAP",
        "paper_type": "synthetic",
        "category": "exact_keyword",
        "question": "How does the Continuous Ephemeral Attestation Protocol (CEAP) establish zero-trust identity between microservices?",
        "expected_terms": ["ephemeral verification key", "hardware enclave", "attestation"],
        "should_refuse": False,
    },
    {
        "id": "ceap_abbreviation_paraphrase",
        "doc_id": "paper:eval_cybersecurity_ceap",
        "doc_title": "CEAP",
        "paper_type": "synthetic",
        "category": "abbreviation",
        "question": "How do Envoy sidecars use mTLS handshakes and TEE hardware measurements for decentralized validation?",
        "expected_terms": ["sidecar", "enclave", "attestation", "validation"],
        "should_refuse": False,
    },
    {
        "id": "ceap_limitations",
        "doc_id": "paper:eval_cybersecurity_ceap",
        "doc_title": "CEAP",
        "paper_type": "synthetic",
        "category": "limitations",
        "question": "What are the documented limitations, clock skew vulnerabilities, and latency overheads of CEAP?",
        "expected_terms": ["clock skew", "side-channel", "cold-start"],
        "should_refuse": False,
    },
    {
        "id": "ceap_cross_negative",
        "doc_id": "paper:eval_cybersecurity_ceap",
        "doc_title": "CEAP",
        "paper_type": "synthetic",
        "category": "cross_domain_negative",
        "question": "What is the CasKin nearest-neighbor free energy threshold for Cas9 bridge helix binding in this paper?",
        "expected_terms": ["insufficient evidence", "not stated in the uploaded document"],
        "should_refuse": True,
    },

    # === CASKIN (CRISPR-Cas9 Kinetic Predictor - Synthetic, 3 pages) ===
    {
        "id": "caskin_exact_keyword",
        "doc_id": "paper:eval_genomics_caskin",
        "doc_title": "CasKin",
        "paper_type": "synthetic",
        "category": "exact_keyword",
        "question": "How does the CasKin kinetic predictor model CRISPR-Cas9 off-target cleavage?",
        "expected_terms": ["kinetic", "markov", "transition", "cleavage", "r-loop"],
        "should_refuse": False,
    },
    {
        "id": "caskin_unseen_paraphrase",
        "doc_id": "paper:eval_genomics_caskin",
        "doc_title": "CasKin",
        "paper_type": "synthetic",
        "category": "unseen_paraphrase",
        "question": "How does RNA unwinding and double-strand break dynamics correlate with mismatch tolerance at canonical PAM loci?",
        "expected_terms": ["pam", "unwinding", "cleavage", "mismatch"],
        "should_refuse": False,
    },
    {
        "id": "caskin_limitations",
        "doc_id": "paper:eval_genomics_caskin",
        "doc_title": "CasKin",
        "paper_type": "synthetic",
        "category": "limitations",
        "question": "What are the biological boundaries, chromatin accessibility constraints, and non-canonical PAM limitations of CasKin?",
        "expected_terms": ["chromatin", "epigenetic", "pam", "complexity"],
        "should_refuse": False,
    },
    {
        "id": "caskin_cross_negative",
        "doc_id": "paper:eval_genomics_caskin",
        "doc_title": "CasKin",
        "paper_type": "synthetic",
        "category": "cross_domain_negative",
        "question": "What is the token validity reduction percentage for Envoy sidecars in this genomics paper?",
        "expected_terms": ["insufficient evidence", "not stated in the uploaded document"],
        "should_refuse": True,
    },
]


def setup_test_environment(service):
    """Ingest evaluation documents into isolated in-memory graph service."""
    parser = PDFParser()
    extractor = ResearchEntityExtractor()

    documents_to_ingest = [
        {
            "key": "memgpt",
            "path": "eval_dataset/memgpt_os.pdf",
            "doc_id": "paper:eval_memgpt_os",
            "title": "MemGPT: Towards LLMs as Operating Systems"
        },
        {
            "key": "atm",
            "path": "sample_research_paper.pdf",
            "doc_id": "paper:eval_atm_memory",
            "title": "Adaptive Topological Memory for Multi-Agent Collaboration"
        },
        {
            "key": "cybersecurity",
            "path": "eval_dataset/cybersecurity_zerotrust.pdf",
            "doc_id": "paper:eval_cybersecurity_ceap",
            "title": "Continuous Ephemeral Attestation Protocol"
        },
        {
            "key": "genomics",
            "path": "eval_dataset/genomics_crispr_editing.pdf",
            "doc_id": "paper:eval_genomics_caskin",
            "title": "CasKin: Kinetic Modeling of CRISPR Cleavage"
        },
    ]

    print("\n--- Ingesting Evaluation Documents (Isolated Local Graph) ---")
    for doc_info in documents_to_ingest:
        with open(doc_info["path"], "rb") as f:
            pdf_bytes = f.read()
        parsed = parser.extract_from_bytes(pdf_bytes, filename=doc_info["path"])
        extracted = extractor.extract_entities(
            text=parsed["full_text"],
            title_hint=parsed["title"] or doc_info["title"],
            pages=parsed["pages"],
            doc_id=doc_info["doc_id"]
        )
        service.repair_document_graph(doc_info["doc_id"], extracted)
        print(f"  [+] Ingested {doc_info['title']} -> {len(extracted['evidence'])} evidence chunks.")


def evaluate_single_mode(
    mode_name: str,
    retrieval_mode: str,
    embedding_provider: Any,
    service: Any,
) -> Dict[str, Any]:
    """Evaluate a specific retrieval configuration on the fixed benchmark."""
    orchestrator = ResearchAgentOrchestrator(
        graph_service=service,
        embedding_provider=embedding_provider
    )

    p5_scores = []
    r5_scores = []
    latencies = []
    refusal_tp = 0
    refusal_fp = 0
    refusal_tn = 0
    refusal_fn = 0
    unsupported_claims = 0
    valid_citations = 0
    total_citations = 0
    isolation_violations = 0

    query_details = []

    for q in EVALUATION_QUERIES:
        t0 = time.time()
        res = orchestrator.answer_question(
            q["question"],
            paper_id=q["doc_id"],
            retrieval_mode=retrieval_mode
        )
        latency_ms = (time.time() - t0) * 1000.0
        latencies.append(latency_ms)

        ans_text = res.get("answer", "")
        citations = res.get("citations", [])
        evidence = res.get("evidence", [])
        is_refusal = (
            res.get("is_out_of_scope", False) or
            "insufficient evidence" in ans_text.lower() or
            "not stated in the uploaded document" in ans_text.lower()
        )

        # Check cross-document isolation
        for cit in citations:
            total_citations += 1
            if cit.get("paper_id") != q["doc_id"]:
                isolation_violations += 1
            elif len(cit.get("passage", "")) > 30:
                valid_citations += 1

        # Evaluate refusal accuracy
        if q["should_refuse"]:
            if is_refusal:
                refusal_tp += 1
            else:
                refusal_fn += 1
                unsupported_claims += 1
        else:
            if is_refusal:
                refusal_fp += 1
            else:
                refusal_tn += 1

        # Precision & Recall @ 5
        top_5 = evidence[:5]
        if q["should_refuse"]:
            p5 = 1.0 if (is_refusal and len(citations) == 0) else 0.0
            r5 = 1.0 if is_refusal else 0.0
        elif q["category"] == "honest_absence":
            p5 = 1.0 if not citations else 0.0
            r5 = 1.0
        else:
            rel_ev = [
                ev for ev in top_5
                if any(term.lower() in ev.get("passage", "").lower() for term in q["expected_terms"])
            ]
            p5 = len(rel_ev) / len(top_5) if top_5 else 0.0
            r5 = 1.0 if len(rel_ev) >= 1 else 0.0

        p5_scores.append(p5)
        r5_scores.append(r5)

        query_details.append({
            "id": q["id"],
            "category": q["category"],
            "paper_type": q["paper_type"],
            "p5": round(p5, 3),
            "r5": round(r5, 3),
            "is_refusal": is_refusal,
            "latency_ms": round(latency_ms, 1),
            "citations": len(citations),
        })

    avg_p5 = sum(p5_scores) / len(p5_scores)
    avg_r5 = sum(r5_scores) / len(r5_scores)
    avg_latency = sum(latencies) / len(latencies)
    p50_latency = sorted(latencies)[len(latencies) // 2]
    p95_latency = sorted(latencies)[int(len(latencies) * 0.95)]

    total_refusals_expected = sum(1 for q in EVALUATION_QUERIES if q["should_refuse"])
    refusal_prec = (
        refusal_tp / (refusal_tp + refusal_fp)
        if (refusal_tp + refusal_fp) > 0 else 1.0
    )
    refusal_rec = (
        refusal_tp / total_refusals_expected
        if total_refusals_expected > 0 else 1.0
    )
    citation_support = (
        valid_citations / total_citations if total_citations > 0 else 1.0
    )

    # Breakdown by query category
    category_breakdown = {}
    for cat in ["exact_keyword", "unseen_paraphrase", "abbreviation", "limitations", "cross_domain_negative", "partial_answer", "out_of_domain"]:
        cat_items = [d for d in query_details if d["category"] == cat]
        if cat_items:
            category_breakdown[cat] = {
                "count": len(cat_items),
                "p5": round(sum(d["p5"] for d in cat_items) / len(cat_items), 3),
                "r5": round(sum(d["r5"] for d in cat_items) / len(cat_items), 3),
            }

    # Breakdown by authentic vs synthetic
    auth_items = [d for d in query_details if d["paper_type"] == "authentic"]
    synth_items = [d for d in query_details if d["paper_type"] == "synthetic"]

    return {
        "config_name": mode_name,
        "retrieval_mode": retrieval_mode,
        "embedding_provider": embedding_provider.get_metadata() if hasattr(embedding_provider, "get_metadata") else {},
        "precision_at_5": round(avg_p5, 3),
        "recall_at_5": round(avg_r5, 3),
        "refusal_precision": round(refusal_prec, 3),
        "refusal_recall": round(refusal_rec, 3),
        "citation_support": round(citation_support, 3),
        "isolation_violations": isolation_violations,
        "unsupported_claims": unsupported_claims,
        "avg_latency_ms": round(avg_latency, 1),
        "p50_latency_ms": round(p50_latency, 1),
        "p95_latency_ms": round(p95_latency, 1),
        "authentic_p5": round(sum(d["p5"] for d in auth_items) / len(auth_items), 3),
        "authentic_r5": round(sum(d["r5"] for d in auth_items) / len(auth_items), 3),
        "synthetic_p5": round(sum(d["p5"] for d in synth_items) / len(synth_items), 3),
        "synthetic_r5": round(sum(d["r5"] for d in synth_items) / len(synth_items), 3),
        "category_breakdown": category_breakdown,
        "query_details": query_details,
    }


def run_full_comparative_experiment():
    """Run all 6 configurations across the expanded benchmark."""
    print("=" * 80)
    print("RESEARCHGRAPH AI: PRETRAINED VS HASHING VS LEXICAL RETRIEVAL BENCHMARK")
    print("=" * 80)

    service = get_graph_service()
    setup_test_environment(service)

    # Initialize Embedding Providers
    hash_prov = get_embedding_provider("hash")
    bge_prov = get_embedding_provider("bge-small")
    minilm_prov = get_embedding_provider("all-minilm")

    configurations = [
        {
            "name": "1. Lexical-Only (Baseline)",
            "retrieval_mode": "lexical_only",
            "provider": hash_prov,
        },
        {
            "name": "2. Hash-Vector (Deterministic 384-d)",
            "retrieval_mode": "vector_only",
            "provider": hash_prov,
        },
        {
            "name": "3. Hash-Hybrid (Hash + Lexical + Graph)",
            "retrieval_mode": "hybrid",
            "provider": hash_prov,
        },
        {
            "name": "4. Pretrained-Vector (all-MiniLM-L6-v2)",
            "retrieval_mode": "vector_only",
            "provider": minilm_prov,
        },
        {
            "name": "5. Pretrained-Vector (BAAI/bge-small-en-v1.5)",
            "retrieval_mode": "vector_only",
            "provider": bge_prov,
        },
        {
            "name": "6. Pretrained-Hybrid (BGE-small + Lexical + Graph)",
            "retrieval_mode": "hybrid",
            "provider": bge_prov,
        },
    ]

    results = []
    print("\n--- Running Benchmark across 6 Configurations ---")
    for cfg in configurations:
        print(f"\nEvaluating: {cfg['name']}...")
        start_mem = get_memory_mb()
        res = evaluate_single_mode(
            mode_name=cfg["name"],
            retrieval_mode=cfg["retrieval_mode"],
            embedding_provider=cfg["provider"],
            service=service,
        )
        end_mem = get_memory_mb()
        res["memory_usage_mb"] = round(end_mem, 1)
        results.append(res)

        print(f"  P@5: {res['precision_at_5']:.3f} | R@5: {res['recall_at_5']:.3f}")
        print(f"  Refusal P: {res['refusal_precision']:.3f} | Refusal R: {res['refusal_recall']:.3f}")
        print(f"  Paraphrase P@5: {res['category_breakdown'].get('unseen_paraphrase', {}).get('p5', 0):.3f} | R@5: {res['category_breakdown'].get('unseen_paraphrase', {}).get('r5', 0):.3f}")
        print(f"  Avg Latency: {res['avg_latency_ms']:.1f}ms | p95: {res['p95_latency_ms']:.1f}ms | Violations: {res['isolation_violations']}")

    # Save comprehensive results
    output_path = "eval_dataset/pretrained_eval_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_queries": len(EVALUATION_QUERIES),
            "configurations": results,
            "system_info": {
                "platform": sys.platform,
                "python_version": sys.version,
                "neo4j_live_status": service.is_using_live_neo4j(),
            }
        }, f, indent=2)

    print(f"\n[+] Results successfully written to {output_path}")
    return results


if __name__ == "__main__":
    run_full_comparative_experiment()
