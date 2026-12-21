"""Task 4: Latency, Token Metrics, and Resilient Fallback Evaluation.
Measures:
1. Warm inference latencies across prompt tokens and generation tokens.
2. Latency p50 and p95 across real model queries.
3. Memory consumption (RSS MB).
4. Ollama offline failure fallback to deterministic engine.
5. Ollama timeout fallback.
6. Malformed JSON recovery.
7. Accurate engine disclosures.
"""

import json
import os
import resource
import sys
import time
from unittest.mock import MagicMock

from src.graph.client import GraphService
from src.config import AppConfig
from src.agent.orchestrator import ResearchAgentOrchestrator
from src.agent.embeddings import get_embedding_provider
from src.agent.llm import get_ollama_provider, GroundedSynthesizer
from src.agent.llm.base import LLMConnectionError, LLMTimeoutError
from eval_dataset.evaluate_adaptive_benchmark import setup_test_environment

def get_memory_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / (1024.0 * 1024.0)
    return usage / 1024.0

def run_task4():
    print("=" * 75)
    print("TASK 4: LATENCY, TOKENS, AND FALLBACK BENCHMARK")
    print("=" * 75)

    service = GraphService(AppConfig(use_mock_fallback=True))
    setup_test_environment(service)
    minilm = get_embedding_provider("all-minilm")
    real_ollama = get_ollama_provider()

    orchestrator = ResearchAgentOrchestrator(
        graph_service=service,
        embedding_provider=minilm,
        llm_provider=real_ollama,
    )

    test_queries = [
        ("paper:eval_memgpt_os", "How does the virtual context management architecture work in MemGPT?"),
        ("paper:eval_memgpt_os", "How does the OS-inspired hierarchical memory system swap information between physical RAM and disk storage?"),
        ("paper:eval_atm_memory", "How does Adaptive Topological Memory use Louvain community detection for topological clustering?"),
        ("paper:eval_cybersecurity_ceap", "How does the Continuous Ephemeral Attestation Protocol (CEAP) establish zero-trust identity between microservices?"),
        ("paper:eval_genomics_caskin", "How does the CasKin kinetic predictor model CRISPR-Cas9 off-target cleavage?"),
    ]

    latencies = []
    token_records = []
    mem_before = get_memory_mb()

    print("\n--- 1. Real Warm Inference Measurements ---")
    for doc_id, q_text in test_queries:
        t0 = time.perf_counter()
        res = orchestrator.answer_question(q_text, paper_id=doc_id, retrieval_mode="adaptive", answer_engine="ollama")
        elapsed = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed)
        p_tokens = res.get("prompt_tokens", 0)
        g_tokens = res.get("generated_tokens", 0)
        token_records.append({"prompt_tokens": p_tokens, "generated_tokens": g_tokens, "latency_ms": round(elapsed, 1)})
        print(f"Query: '{q_text[:45]}...' -> {round(elapsed, 1)}ms | PromptTokens: {p_tokens} | GenTokens: {g_tokens}")

    mem_after = get_memory_mb()
    sorted_lats = sorted(latencies)
    p50_lat = sorted_lats[len(sorted_lats) // 2]
    p95_lat = sorted_lats[int(len(sorted_lats) * 0.95)]
    mean_lat = sum(latencies) / len(latencies)

    # --- 2. Fallback Tests ---
    print("\n--- 2. Resilient Fallback Testing ---")

    # A. Offline Ollama Fallback
    mock_offline_llm = MagicMock()
    mock_offline_llm.health_check.return_value = {"connected": False, "status": "disconnected"}
    mock_offline_llm.generate_structured.side_effect = LLMConnectionError("Ollama daemon offline at 127.0.0.1:11434")

    offline_orchestrator = ResearchAgentOrchestrator(
        graph_service=service,
        embedding_provider=minilm,
        llm_provider=mock_offline_llm,
    )
    t_off0 = time.perf_counter()
    off_res = offline_orchestrator.answer_question(
        "How does virtual context management work?",
        paper_id="paper:eval_memgpt_os",
        answer_engine="ollama",
    )
    t_off_elapsed = (time.perf_counter() - t_off0) * 1000.0

    print(f"Offline Daemon Fallback: engine={off_res.get('answer_engine')} | grounded={off_res.get('is_grounded')} | latency={round(t_off_elapsed, 1)}ms")
    assert off_res.get("answer_engine") == "deterministic", "Failed offline fallback"
    assert len(off_res.get("citations", [])) > 0, "Missing citations in offline fallback"

    # B. Timeout Fallback
    mock_timeout_llm = MagicMock()
    mock_timeout_llm.health_check.return_value = {"connected": True, "status": "ready"}
    mock_timeout_llm.generate_structured.side_effect = LLMTimeoutError("Inference timed out after 45.0s")

    timeout_orchestrator = ResearchAgentOrchestrator(
        graph_service=service,
        embedding_provider=minilm,
        llm_provider=mock_timeout_llm,
    )
    timeout_res = timeout_orchestrator.answer_question(
        "How does virtual context management work?",
        paper_id="paper:eval_memgpt_os",
        answer_engine="ollama",
    )
    print(f"Inference Timeout Fallback: engine={timeout_res.get('answer_engine')} | citations={len(timeout_res.get('citations', []))}")
    assert timeout_res.get("answer_engine") == "deterministic", "Failed timeout fallback"

    # C. Malformed JSON Graceful Recovery
    mock_malformed_llm = MagicMock()
    mock_malformed_llm.health_check.return_value = {"connected": True, "status": "ready"}
    mock_malformed_llm.model_metadata.return_value = {"provider": "ollama", "model_name": "qwen3:4b"}
    # LLM returns unexpected JSON shape without 'claims' or 'summary'
    mock_malformed_llm.generate_structured.return_value = {
        "parsed": {"unexpected_key": "raw text output without schema compliance"},
        "raw_text": "raw text",
        "prompt_eval_count": 450,
        "eval_count": 60,
    }

    malformed_orchestrator = ResearchAgentOrchestrator(
        graph_service=service,
        embedding_provider=minilm,
        llm_provider=mock_malformed_llm,
    )
    malformed_res = malformed_orchestrator.answer_question(
        "How does virtual context management work?",
        paper_id="paper:eval_memgpt_os",
        answer_engine="ollama",
    )
    print(f"Malformed JSON Recovery: is_out_of_scope={malformed_res.get('is_out_of_scope')} | answer_engine={malformed_res.get('answer_engine')}")
    # Verifier catches zero verified claims and safely withholds/refuses
    assert malformed_res.get("is_out_of_scope") is True

    report = {
        "mean_latency_ms": round(mean_lat, 1),
        "p50_latency_ms": round(p50_lat, 1),
        "p95_latency_ms": round(p95_lat, 1),
        "memory_peak_mb": round(mem_after, 1),
        "token_metrics": token_records,
        "offline_fallback_verified": off_res.get("answer_engine") == "deterministic",
        "timeout_fallback_verified": timeout_res.get("answer_engine") == "deterministic",
        "malformed_json_recovery_verified": malformed_res.get("is_out_of_scope") is True,
    }

    out_file = "eval_dataset/task4_latency_fallback_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n[+] Task 4 Report written to {out_file}")
    print(f"Summary: Mean={round(mean_lat, 1)}ms | p50={round(p50_lat, 1)}ms | p95={round(p95_lat, 1)}ms | Memory={round(mem_after, 1)}MB")
    return report

if __name__ == "__main__":
    run_task4()
