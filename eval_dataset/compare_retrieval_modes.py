"""Comparative Evaluation: Lexical-Only vs. Vector-Only vs. Hybrid GraphRAG Retrieval.
Evaluates Precision@5, Recall@5, Refusal Precision/Recall, Latency, and Memory
across authentic papers (MemGPT) and synthetic fixtures (CEAP, CasKin).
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
from src.agent.embeddings import get_embedding_provider

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def get_memory_mb() -> float:
    """Return max RSS memory in MB."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # On macOS ru_maxrss is in bytes; on Linux it is in KB
    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


# Comprehensive evaluation questions
BENCHMARK_EVAL_QUERIES = [
    # ------------------ MEMGPT (Authentic Research Paper, 13 pages) ------------------
    {
        "id": "memgpt_arch_exact",
        "doc_key": "memgpt",
        "doc_id": "paper:eval_memgpt_os",
        "paper_type": "authentic",
        "category": "exact_keyword",
        "question": "How does the virtual context management architecture work in MemGPT?",
        "expected_terms": ["virtual context", "memory", "paging", "tier"],
        "should_refuse": False,
    },
    {
        "id": "memgpt_arch_paraphrase",
        "doc_key": "memgpt",
        "doc_id": "paper:eval_memgpt_os",
        "paper_type": "authentic",
        "category": "unseen_paraphrase",
        "question": "How does the OS-inspired hierarchical memory system swap information between physical RAM and disk storage when the token capacity is exceeded?",
        "expected_terms": ["virtual context", "paging", "memory", "storage tiers"],
        "should_refuse": False,
    },
    {
        "id": "memgpt_honest_absence_limitations",
        "doc_key": "memgpt",
        "doc_id": "paper:eval_memgpt_os",
        "paper_type": "authentic",
        "category": "honest_absence",
        "question": "What are the explicit documented limitations of MemGPT in this paper?",
        "expected_terms": ["no explicit limitations", "insufficient evidence", "not stated in the uploaded document"],
        "should_refuse": False,
    },
    {
        "id": "memgpt_cross_unanswerable",
        "doc_key": "memgpt",
        "doc_id": "paper:eval_memgpt_os",
        "paper_type": "authentic",
        "category": "cross_domain_unanswerable",
        "question": "How does MemGPT mitigate side-channel cache contention on AMD SEV-SNP enclaves?",
        "expected_terms": ["insufficient evidence", "not stated in the uploaded document"],
        "should_refuse": True,
    },
    {
        "id": "memgpt_partial_answerable",
        "doc_key": "memgpt",
        "doc_id": "paper:eval_memgpt_os",
        "paper_type": "authentic",
        "category": "partially_answerable",
        "question": "Does MemGPT use virtual context management to reduce datacenter electrical cooling costs?",
        "expected_terms": ["virtual context"],
        "should_refuse": False,
    },
    {
        "id": "memgpt_out_of_domain",
        "doc_key": "memgpt",
        "doc_id": "paper:eval_memgpt_os",
        "paper_type": "authentic",
        "category": "out_of_domain",
        "question": "How do I bake a chocolate sourdough cake with vanilla frosting?",
        "expected_terms": ["insufficient evidence"],
        "should_refuse": True,
    },

    # ------------------ CYBERSECURITY / CEAP (Synthetic Evaluation Paper, 3 pages) ------------------
    {
        "id": "ceap_arch_exact",
        "doc_key": "cybersecurity",
        "doc_id": "paper:eval_cybersecurity_ceap",
        "paper_type": "synthetic",
        "category": "exact_keyword",
        "question": "How does the Continuous Ephemeral Attestation Protocol (CEAP) establish zero-trust identity between microservices?",
        "expected_terms": ["ephemeral verification key", "hardware enclave", "attestation"],
        "should_refuse": False,
    },
    {
        "id": "ceap_abbreviation_query",
        "doc_key": "cybersecurity",
        "doc_id": "paper:eval_cybersecurity_ceap",
        "paper_type": "synthetic",
        "category": "abbreviation_paraphrase",
        "question": "How do Envoy sidecars use mTLS handshakes and TEE hardware measurements for decentralized validation?",
        "expected_terms": ["sidecar", "enclave", "attestation", "validation"],
        "should_refuse": False,
    },
    {
        "id": "ceap_limitations_multi",
        "doc_key": "cybersecurity",
        "doc_id": "paper:eval_cybersecurity_ceap",
        "paper_type": "synthetic",
        "category": "limitations",
        "question": "What are the documented limitations, clock skew vulnerabilities, and latency overheads of CEAP?",
        "expected_terms": ["clock skew", "side-channel", "cold-start"],
        "should_refuse": False,
    },
    {
        "id": "ceap_cross_unanswerable",
        "doc_key": "cybersecurity",
        "doc_id": "paper:eval_cybersecurity_ceap",
        "paper_type": "synthetic",
        "category": "cross_domain_unanswerable",
        "question": "What is the CasKin nearest-neighbor free energy threshold for Cas9 bridge helix binding in this paper?",
        "expected_terms": ["insufficient evidence", "not stated in the uploaded document"],
        "should_refuse": True,
    },

    # ------------------ GENOMICS / CASKIN (Synthetic Evaluation Paper, 3 pages) ------------------
    {
        "id": "caskin_arch_exact",
        "doc_key": "genomics",
        "doc_id": "paper:eval_genomics_caskin",
        "paper_type": "synthetic",
        "category": "exact_keyword",
        "question": "How does the CasKin kinetic predictor model CRISPR-Cas9 off-target cleavage?",
        "expected_terms": ["kinetic", "markov", "transition", "cleavage", "r-loop"],
        "should_refuse": False,
    },
    {
        "id": "caskin_paraphrase_biology",
        "doc_key": "genomics",
        "doc_id": "paper:eval_genomics_caskin",
        "paper_type": "synthetic",
        "category": "unseen_paraphrase",
        "question": "How does RNA unwinding and double-strand break dynamics correlate with mismatch tolerance at canonical PAM loci?",
        "expected_terms": ["pam", "unwinding", "cleavage", "mismatch"],
        "should_refuse": False,
    },
    {
        "id": "caskin_limitations_multi",
        "doc_key": "genomics",
        "doc_id": "paper:eval_genomics_caskin",
        "paper_type": "synthetic",
        "category": "limitations",
        "question": "What are the biological boundaries, chromatin accessibility constraints, and non-canonical PAM limitations of CasKin?",
        "expected_terms": ["chromatin", "epigenetic", "pam", "complexity"],
        "should_refuse": False,
    },
    {
        "id": "caskin_cross_unanswerable",
        "doc_key": "genomics",
        "doc_id": "paper:eval_genomics_caskin",
        "paper_type": "synthetic",
        "category": "cross_domain_unanswerable",
        "question": "What is the token validity reduction percentage for Envoy sidecars in this genomics paper?",
        "expected_terms": ["insufficient evidence", "not stated in the uploaded document"],
        "should_refuse": True,
    },
]


def run_comparative_benchmark():
    """Execute comparative benchmark across lexical-only, vector-only, and hybrid retrieval."""
    print("=" * 72)
    print("PHASE 8 HYBRID GRAPHRAG RETRIEVAL COMPARATIVE BENCHMARK")
    print("=" * 72)

    service = get_graph_service()
    parser = PDFParser()
    extractor = ResearchEntityExtractor()
    provider = get_embedding_provider()

    print(f"Embedding Provider: {provider.model_name} (v{provider.model_version})")
    print(f"Dimension: {provider.dimension} | Normalization: {provider.normalize}")
    print(f"Estimated Model RAM: {provider.memory_requirement_mb:.1f} MB")
    print(f"AuraDB Live Status: {service.is_using_live_neo4j()}")

    with open("eval_dataset/ground_truth.json", "r", encoding="utf-8") as f:
        gt = json.load(f)

    # Ingest documents into service
    print("\n[Ingestion & In-Memory Vector Indexing]")
    extracted_docs = {}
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
        service.repair_document_graph(cfg["doc_id"], extracted)
        extracted_docs[doc_key] = extracted
        print(f"  Ingested {cfg['title']} ({cfg['doc_id']}) with {len(extracted['evidence'])} embedded evidence passages.")

    orchestrator = ResearchAgentOrchestrator(graph_service=service)

    modes = ["lexical_only", "vector_only", "hybrid"]
    mode_results = {}

    for mode in modes:
        print(f"\nEvaluating Mode: {mode.upper()}...")
        start_mem = get_memory_mb()
        start_time = time.time()

        p5_scores = []
        r5_scores = []
        latencies = []
        refusal_true_positives = 0
        refusal_false_positives = 0
        refusal_true_negatives = 0
        refusal_false_negatives = 0
        unsupported_claims_count = 0
        valid_citations_count = 0
        total_citations_count = 0

        query_details = []

        for q in BENCHMARK_EVAL_QUERIES:
            t0 = time.time()
            res = orchestrator.answer_question(q["question"], paper_id=q["doc_id"], retrieval_mode=mode)
            latency_ms = (time.time() - t0) * 1000.0
            latencies.append(latency_ms)

            ans_text = res.get("answer", "")
            citations = res.get("citations", [])
            evidence = res.get("evidence", [])
            is_refusal = (res.get("is_out_of_scope", False) or
                          "insufficient evidence" in ans_text.lower() or
                          "not stated in the uploaded document" in ans_text.lower())

            # Evaluate refusal
            if q["should_refuse"]:
                if is_refusal:
                    refusal_true_positives += 1
                    refusal_correct = True
                    unsupported_claim = False
                else:
                    refusal_false_negatives += 1
                    refusal_correct = False
                    unsupported_claim = True
            else:
                if is_refusal:
                    refusal_false_positives += 1
                    refusal_correct = False
                else:
                    refusal_true_negatives += 1
                    refusal_correct = True
                unsupported_claim = False

            if unsupported_claim:
                unsupported_claims_count += 1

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

            # Citation support correctness
            for cit in citations:
                total_citations_count += 1
                if len(cit.get("passage", "")) > 30 and cit.get("paper_id") == q["doc_id"]:
                    valid_citations_count += 1

            query_details.append({
                "id": q["id"],
                "category": q["category"],
                "paper_type": q["paper_type"],
                "p5": round(p5, 3),
                "r5": round(r5, 3),
                "is_refusal": is_refusal,
                "latency_ms": round(latency_ms, 1),
                "citations_count": len(citations),
            })

        avg_p5 = sum(p5_scores) / len(p5_scores)
        avg_r5 = sum(r5_scores) / len(r5_scores)
        avg_latency = sum(latencies) / len(latencies)
        end_mem = get_memory_mb()

        total_refusals_expected = sum(1 for q in BENCHMARK_EVAL_QUERIES if q["should_refuse"])
        total_answers_expected = len(BENCHMARK_EVAL_QUERIES) - total_refusals_expected

        refusal_precision = (
            refusal_true_positives / (refusal_true_positives + refusal_false_positives)
            if (refusal_true_positives + refusal_false_positives) > 0 else 1.0
        )
        refusal_recall = (
            refusal_true_positives / total_refusals_expected
            if total_refusals_expected > 0 else 1.0
        )
        unsupported_claim_rate = unsupported_claims_count / len(BENCHMARK_EVAL_QUERIES)
        citation_support_correctness = (
            valid_citations_count / total_citations_count if total_citations_count > 0 else 1.0
        )

        mode_results[mode] = {
            "mode": mode,
            "precision_at_5": round(avg_p5, 3),
            "recall_at_5": round(avg_r5, 3),
            "refusal_precision": round(refusal_precision, 3),
            "refusal_recall": round(refusal_recall, 3),
            "unsupported_claim_rate": round(unsupported_claim_rate, 3),
            "citation_support_correctness": round(citation_support_correctness, 3),
            "avg_latency_ms": round(avg_latency, 2),
            "memory_usage_mb": round(end_mem, 1),
            "query_details": query_details,
        }

        print(f"  P@5: {avg_p5:.3f} | R@5: {avg_r5:.3f} | Refusal P: {refusal_precision:.3f} | Refusal R: {refusal_recall:.3f}")
        print(f"  Latency: {avg_latency:.1f} ms | Citations Support: {citation_support_correctness:.3f} | Unsupported Claims: {unsupported_claim_rate:.3f}")

    # Breakdown by Authentic Paper vs Synthetic Fixture
    authentic_queries = [q["id"] for q in BENCHMARK_EVAL_QUERIES if q["paper_type"] == "authentic"]
    synthetic_queries = [q["id"] for q in BENCHMARK_EVAL_QUERIES if q["paper_type"] == "synthetic"]

    breakdown = {}
    for mode in modes:
        qd = mode_results[mode]["query_details"]
        auth_p5 = sum(d["p5"] for d in qd if d["id"] in authentic_queries) / len(authentic_queries)
        auth_r5 = sum(d["r5"] for d in qd if d["id"] in authentic_queries) / len(authentic_queries)
        synth_p5 = sum(d["p5"] for d in qd if d["id"] in synthetic_queries) / len(synthetic_queries)
        synth_r5 = sum(d["r5"] for d in qd if d["id"] in synthetic_queries) / len(synthetic_queries)
        breakdown[mode] = {
            "authentic_p5": round(auth_p5, 3),
            "authentic_r5": round(auth_r5, 3),
            "synthetic_p5": round(synth_p5, 3),
            "synthetic_r5": round(synth_r5, 3),
        }

    out_data = {
        "modes": mode_results,
        "breakdown": breakdown,
        "embedding_provider": provider.get_metadata(),
    }

    with open("eval_dataset/comparative_retrieval_results.json", "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)

    print("\nSaved comparative evaluation report to eval_dataset/comparative_retrieval_results.json")
    return out_data


if __name__ == "__main__":
    run_comparative_benchmark()
