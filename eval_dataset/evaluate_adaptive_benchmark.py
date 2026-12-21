"""Comprehensive Comparative Benchmark: Lexical vs Pretrained Hybrid vs Adaptive Retrieval.

Measures:
- Precision@5, Recall@5
- Paraphrase coverage (Precision@5 and Recall@5 on conceptual paraphrases)
- Safe refusal precision and recall
- Citation support (% valid grounded citations)
- Latency (mean, p50, p95 in ms)
- CPU time (mean, p50, p95 in ms)
- Memory consumption (RSS in MB)
- Fast-path vs Semantic escalation routing statistics
- False refusal audit and document tradeoffs

Dataset:
- 4 Research Documents (2 authentic: MemGPT 13p, ATM 2p; 2 synthetic: CEAP 3p, CasKin 3p)
- 19 Standard Baseline Queries + 6 Diverse Held-Out Queries = 25 Total Queries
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
from src.agent.embedding_cache import get_embedding_cache

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def get_memory_mb() -> float:
    """Return max RSS memory in MB."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0


# ---------------------------------------------------------------------------
# 25 Evaluation Queries: 19 Standard Baseline + 6 Diverse Held-Out
# ---------------------------------------------------------------------------
BENCHMARK_QUERIES = [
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
        "is_held_out": False,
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
        "is_held_out": False,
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
        "is_held_out": False,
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
        "is_held_out": False,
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
        "is_held_out": False,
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
        "is_held_out": False,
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
        "is_held_out": False,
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
        "is_held_out": False,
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
        "is_held_out": False,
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
        "is_held_out": False,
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
        "is_held_out": False,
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
        "is_held_out": False,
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
        "is_held_out": False,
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
        "is_held_out": False,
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
        "is_held_out": False,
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
        "is_held_out": False,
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
        "is_held_out": False,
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
        "is_held_out": False,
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
        "is_held_out": False,
    },

    # === DIVERSE HELD-OUT CASES (6 Additional Evaluative Scenarios) ===
    {
        "id": "heldout_memgpt_event_tokens",
        "doc_id": "paper:eval_memgpt_os",
        "doc_title": "MemGPT",
        "paper_type": "authentic",
        "category": "unseen_paraphrase",
        "question": "How does the hierarchical virtual memory subsystem track event queues and external context during recursive conversational updates?",
        "expected_terms": ["context", "memory", "event", "queue", "virtual"],
        "should_refuse": False,
        "is_held_out": True,
    },
    {
        "id": "heldout_atm_clustering_walk",
        "doc_id": "paper:eval_atm_memory",
        "doc_title": "ATM",
        "paper_type": "authentic",
        "category": "unseen_paraphrase",
        "question": "What algorithmic mechanism partitions temporal episodic observations into dense subgraphs for personalized agent recall?",
        "expected_terms": ["clustering", "louvain", "topological", "recall", "episodic"],
        "should_refuse": False,
        "is_held_out": True,
    },
    {
        "id": "heldout_ceap_crypto_handshake",
        "doc_id": "paper:eval_cybersecurity_ceap",
        "doc_title": "CEAP",
        "paper_type": "synthetic",
        "category": "unseen_paraphrase",
        "question": "How does the protocol guarantee microservice identity freshness without contacting a central root of trust during every communication?",
        "expected_terms": ["ephemeral", "attestation", "enclave", "verification"],
        "should_refuse": False,
        "is_held_out": True,
    },
    {
        "id": "heldout_caskin_energy_binding",
        "doc_id": "paper:eval_genomics_caskin",
        "doc_title": "CasKin",
        "paper_type": "synthetic",
        "category": "unseen_paraphrase",
        "question": "How do transition rate matrices and free energy penalties govern Cas9 binding stability when guide-target base pairs mismatch?",
        "expected_terms": ["markov", "transition", "kinetic", "mismatch", "cleavage", "energy"],
        "should_refuse": False,
        "is_held_out": True,
    },
    {
        "id": "heldout_adversarial_blend",
        "doc_id": "paper:eval_memgpt_os",
        "doc_title": "MemGPT",
        "paper_type": "authentic",
        "category": "cross_domain_negative",
        "question": "How does MemGPT execute Louvain community clustering to segment multi-agent episodic memory traces?",
        "expected_terms": ["insufficient evidence", "not stated in the uploaded document"],
        "should_refuse": True,
        "is_held_out": True,
    },
    {
        "id": "heldout_out_of_domain",
        "doc_id": "paper:eval_cybersecurity_ceap",
        "doc_title": "CEAP",
        "paper_type": "synthetic",
        "category": "out_of_domain",
        "question": "What is the optimal aerodynamic wing sweep angle to minimize wave drag in supersonic aircraft design?",
        "expected_terms": ["insufficient evidence", "not stated in the uploaded document"],
        "should_refuse": True,
        "is_held_out": True,
    },
]


def setup_test_environment(service):
    """Ingest evaluation documents into isolated in-memory graph service with precomputed embeddings."""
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

    print("\n--- Ingesting Benchmark Documents (Isolated In-Memory Graph with Precomputed Embeddings) ---")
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
    """Evaluate a specific retrieval configuration across the full query set."""
    orchestrator = ResearchAgentOrchestrator(
        graph_service=service,
        embedding_provider=embedding_provider
    )

    latencies_ms = []
    cpu_times_ms = []

    p5_scores = []
    r5_scores = []
    refusal_tp = 0
    refusal_fp = 0
    refusal_tn = 0
    refusal_fn = 0
    unsupported_claims = 0
    valid_citations = 0
    total_citations = 0
    isolation_violations = 0

    fast_path_count = 0
    escalated_count = 0

    query_details = []
    false_refusals = []

    for q in BENCHMARK_QUERIES:
        t_wall_0 = time.perf_counter()
        t_cpu_0 = time.process_time()

        res = orchestrator.answer_question(
            q["question"],
            paper_id=q["doc_id"],
            retrieval_mode=retrieval_mode
        )

        latency_ms = (time.perf_counter() - t_wall_0) * 1000.0
        cpu_ms = (time.process_time() - t_cpu_0) * 1000.0

        latencies_ms.append(latency_ms)
        cpu_times_ms.append(cpu_ms)

        ans_text = res.get("answer", "")
        citations = res.get("citations", [])
        evidence = res.get("evidence", [])
        strategy = res.get("retrieval_strategy", "default")
        effective_mode = res.get("effective_retrieval_mode", retrieval_mode)

        if strategy == "adaptive_fast_path":
            fast_path_count += 1
        elif strategy == "adaptive_semantic_escalated":
            escalated_count += 1

        is_refusal = (
            res.get("is_out_of_scope", False) or
            "insufficient evidence" in ans_text.lower() or
            "not stated in the uploaded document" in ans_text.lower()
        )

        # Cross-document isolation
        for cit in citations:
            total_citations += 1
            if cit.get("paper_id") != q["doc_id"]:
                isolation_violations += 1
            elif len(cit.get("passage", "")) > 30:
                valid_citations += 1

        # Refusal evaluation
        if q["should_refuse"]:
            if is_refusal:
                refusal_tp += 1
            else:
                refusal_fn += 1
                unsupported_claims += 1
        else:
            if is_refusal:
                refusal_fp += 1
                false_refusals.append({
                    "id": q["id"],
                    "question": q["question"],
                    "doc_title": q["doc_title"],
                    "reason": "Legitimate question falsely rejected as out-of-scope/insufficient evidence"
                })
            else:
                refusal_tn += 1

        # P@5 and R@5 computation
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
            "is_held_out": q.get("is_held_out", False),
            "p5": round(p5, 3),
            "r5": round(r5, 3),
            "is_refusal": is_refusal,
            "strategy": strategy,
            "effective_mode": effective_mode,
            "latency_ms": round(latency_ms, 2),
            "cpu_ms": round(cpu_ms, 2),
            "citations": len(citations),
        })

    # Overall metrics (All 25 queries)
    avg_p5 = sum(p5_scores) / len(p5_scores)
    avg_r5 = sum(r5_scores) / len(r5_scores)
    avg_latency = sum(latencies_ms) / len(latencies_ms)
    sorted_latencies = sorted(latencies_ms)
    p50_latency = sorted_latencies[len(sorted_latencies) // 2]
    p95_latency = sorted_latencies[int(len(sorted_latencies) * 0.95)]

    avg_cpu = sum(cpu_times_ms) / len(cpu_times_ms)
    sorted_cpus = sorted(cpu_times_ms)
    p50_cpu = sorted_cpus[len(sorted_cpus) // 2]
    p95_cpu = sorted_cpus[int(len(sorted_cpus) * 0.95)]

    total_refusals_expected = sum(1 for q in BENCHMARK_QUERIES if q["should_refuse"])
    refusal_prec = refusal_tp / (refusal_tp + refusal_fp) if (refusal_tp + refusal_fp) > 0 else 1.0
    refusal_rec = refusal_tp / total_refusals_expected if total_refusals_expected > 0 else 1.0
    citation_support = valid_citations / total_citations if total_citations > 0 else 1.0

    # 19 Baseline queries metrics (Direct 1:1 comparison to baseline)
    base_indices = [i for i, q in enumerate(BENCHMARK_QUERIES) if not q.get("is_held_out", False)]
    base_p5 = sum(p5_scores[i] for i in base_indices) / len(base_indices)
    base_r5 = sum(r5_scores[i] for i in base_indices) / len(base_indices)
    base_lats = [latencies_ms[i] for i in base_indices]
    base_avg_lat = sum(base_lats) / len(base_lats)

    # 6 Held-out queries metrics
    held_indices = [i for i, q in enumerate(BENCHMARK_QUERIES) if q.get("is_held_out", False)]
    held_p5 = sum(p5_scores[i] for i in held_indices) / len(held_indices)
    held_r5 = sum(r5_scores[i] for i in held_indices) / len(held_indices)
    held_lats = [latencies_ms[i] for i in held_indices]
    held_avg_lat = sum(held_lats) / len(held_lats)

    # Paraphrase specific coverage (all unseen paraphrases)
    para_items = [d for d in query_details if d["category"] == "unseen_paraphrase"]
    para_p5 = sum(d["p5"] for d in para_items) / len(para_items) if para_items else 0.0
    para_r5 = sum(d["r5"] for d in para_items) / len(para_items) if para_items else 0.0

    return {
        "config_name": mode_name,
        "retrieval_mode": retrieval_mode,
        "embedding_provider": embedding_provider.get_metadata() if hasattr(embedding_provider, "get_metadata") else {},
        "all_queries_25": {
            "p5": round(avg_p5, 3),
            "r5": round(avg_r5, 3),
            "latency_mean_ms": round(avg_latency, 1),
            "latency_p50_ms": round(p50_latency, 1),
            "latency_p95_ms": round(p95_latency, 1),
            "cpu_mean_ms": round(avg_cpu, 1),
            "cpu_p50_ms": round(p50_cpu, 1),
            "cpu_p95_ms": round(p95_cpu, 1),
        },
        "baseline_queries_19": {
            "p5": round(base_p5, 3),
            "r5": round(base_r5, 3),
            "latency_mean_ms": round(base_avg_lat, 1),
        },
        "heldout_queries_6": {
            "p5": round(held_p5, 3),
            "r5": round(held_r5, 3),
            "latency_mean_ms": round(held_avg_lat, 1),
        },
        "paraphrase_coverage": {
            "count": len(para_items),
            "p5": round(para_p5, 3),
            "r5": round(para_r5, 3),
        },
        "refusal_metrics": {
            "refusal_precision": round(refusal_prec, 3),
            "refusal_recall": round(refusal_rec, 3),
            "true_positives": refusal_tp,
            "false_positives": refusal_fp,
            "true_negatives": refusal_tn,
            "false_negatives": refusal_fn,
        },
        "routing_metrics": {
            "fast_path_count": fast_path_count,
            "escalated_count": escalated_count,
            "total_queries": len(BENCHMARK_QUERIES),
        },
        "citation_support": round(citation_support, 3),
        "isolation_violations": isolation_violations,
        "unsupported_claims": unsupported_claims,
        "false_refusals": false_refusals,
        "query_details": query_details,
    }


def run_benchmark():
    """Run full comparative benchmark across 5 core architectures."""
    print("=" * 85)
    print("RESEARCHGRAPH AI: STAGE 5 ARCHITECTURAL RETRIEVAL BENCHMARK")
    print("=" * 85)

    service = get_graph_service()
    setup_test_environment(service)

    # Initialize providers
    minilm_prov = get_embedding_provider("all-minilm")
    bge_prov = get_embedding_provider("bge-small")

    configurations = [
        {
            "name": "1. Lexical-Only Baseline",
            "retrieval_mode": "lexical_only",
            "provider": minilm_prov,
        },
        {
            "name": "2. Pretrained Hybrid (all-MiniLM-L6-v2, Always-On)",
            "retrieval_mode": "hybrid",
            "provider": minilm_prov,
        },
        {
            "name": "3. Pretrained Hybrid (BAAI/bge-small-en-v1.5, Always-On)",
            "retrieval_mode": "hybrid",
            "provider": bge_prov,
        },
        {
            "name": "4. Adaptive Retrieval (all-MiniLM-L6-v2)",
            "retrieval_mode": "adaptive",
            "provider": minilm_prov,
        },
        {
            "name": "5. Adaptive Retrieval (BAAI/bge-small-en-v1.5)",
            "retrieval_mode": "adaptive",
            "provider": bge_prov,
        },
    ]

    results = []
    print("\n--- Executing Benchmark Across 5 Architectures ---")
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

        b19 = res["baseline_queries_19"]
        h6 = res["heldout_queries_6"]
        all25 = res["all_queries_25"]
        para = res["paraphrase_coverage"]
        ref = res["refusal_metrics"]
        rout = res["routing_metrics"]

        print(f"  [19 Baseline] P@5: {b19['p5']:.3f} | R@5: {b19['r5']:.3f} | Mean Latency: {b19['latency_mean_ms']:.1f}ms")
        print(f"  [6 Held-Out]  P@5: {h6['p5']:.3f} | R@5: {h6['r5']:.3f} | Mean Latency: {h6['latency_mean_ms']:.1f}ms")
        print(f"  [Overall 25]  P@5: {all25['p5']:.3f} | R@5: {all25['r5']:.3f} | Latency: {all25['latency_mean_ms']:.1f}ms (p50: {all25['latency_p50_ms']:.1f}ms, p95: {all25['latency_p95_ms']:.1f}ms)")
        print(f"  [Paraphrase]  P@5: {para['p5']:.3f} | R@5: {para['r5']:.3f}")
        print(f"  [Refusal]     Precision: {ref['refusal_precision']:.3f} | Recall: {ref['refusal_recall']:.3f} (FP: {ref['false_positives']}, FN: {ref['false_negatives']})")
        if rout["fast_path_count"] > 0 or rout["escalated_count"] > 0:
            print(f"  [Routing]     Fast-Path: {rout['fast_path_count']} | Semantic Escalated: {rout['escalated_count']}")
        print(f"  [Resource]    CPU Mean: {all25['cpu_mean_ms']:.1f}ms | RAM: {res['memory_usage_mb']:.1f}MB | Isolation Violations: {res['isolation_violations']}")

    # Save to JSON
    output_path = "eval_dataset/adaptive_benchmark_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_queries": len(BENCHMARK_QUERIES),
            "baseline_query_count": len([q for q in BENCHMARK_QUERIES if not q['is_held_out']]),
            "heldout_query_count": len([q for q in BENCHMARK_QUERIES if q['is_held_out']]),
            "configurations": results,
            "cache_stats": get_embedding_cache().get_stats(),
        }, f, indent=2)

    print(f"\n[+] Full results written to {output_path}")


if __name__ == "__main__":
    run_benchmark()
