"""Domain lexicon, stopword filtering, synonym expansion, and query intent helpers.

Centralizes scientific terminology and shared lexical matching primitives so
retrieval scoring and out-of-scope guardrails use a single source of truth.
"""

from dataclasses import dataclass
import re
from typing import Iterable, List, Optional, Set


RESEARCH_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can", "cannot", "could", "did", "do", "does", "doing", "down", "during", "each",
    "few", "for", "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is", "isn't", "it",
    "its", "itself", "me", "more", "most", "my", "myself", "no", "nor", "not", "of", "off",
    "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over",
    "own", "same", "she", "should", "so", "some", "such", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "wasn't", "we", "were", "weren't",
    "what", "when", "where", "which", "while", "who", "whom", "why", "with", "would", "you",
    "your", "yours", "yourself", "yourselves",
    # Generic academic meta-terms that do not establish domain-specific content relevance on their own
    "paper", "papers", "study", "studies", "approach", "approaches", "method", "methods",
    "methodology", "model", "models", "system", "systems", "framework", "frameworks",
    "architecture", "architectures", "algorithm", "algorithms", "technique", "techniques",
    "work", "works", "author", "authors", "propose", "proposes", "proposed", "describe",
    "describes", "described", "use", "uses", "used", "using", "evaluate", "evaluates",
    "evaluated", "evaluation", "evaluations", "experiment", "experiments", "experimental",
    "result", "results", "limitation", "limitations", "analysis", "finding", "findings",
    "investigate", "investigates", "investigated", "discuss", "discusses", "discussed",
    "show", "shows", "shown", "present", "presents", "presented", "provide", "provides",
    "provided", "table", "figure", "section", "overview", "document", "documents",
    "publication", "report", "reported",
}

SCIENTIFIC_SYNONYMS = {
    # Security / Service Mesh / Confidential Computing
    "attestation": ["quote", "enclave", "tpm", "tee", "sev", "snp", "sgx", "measured boot", "verification key", "remote attestation"],
    "sidecar": ["envoy", "proxy", "service mesh", "istio", "daemon"],
    "mesh": ["service mesh", "microservice", "envoy", "mtls", "peer"],
    "enclave": ["tee", "sev", "snp", "sgx", "confidential computing", "hardware measurement"],
    "mtls": ["mutual tls", "transport layer security", "tls", "handshake"],
    "sidechannel": ["cache contention", "microarchitectural attack", "timing attack", "timing channel", "l3 contention", "side channel attack"],
    "side-channel": ["cache contention", "microarchitectural attack", "timing attack", "timing channel", "l3 contention", "side channel attack"],
    "zerotrust": ["zero-trust", "ztna", "continuous authentication", "least privilege"],
    "zero-trust": ["zerotrust", "ztna", "continuous authentication", "least privilege"],
    "latency": ["overhead", "delay", "tail latency", "p99", "cold-start", "cold start", "handshake time", "execution time"],
    "throughput": ["bandwidth", "requests per second", "rps", "qps"],
    "skew": ["clock skew", "drift", "temporal synchronization", "ntp"],

    # AI / OS / Virtual Memory
    "virtual": ["virtual context", "virtual memory", "paging", "tier"],
    "memory": ["context window", "hierarchical memory", "working context", "archival", "recall", "fifo", "eviction", "storage", "paging"],
    "paging": ["page out", "eviction", "swap", "memory pressure", "hierarchical"],
    "operating": ["os", "kernel", "interrupt", "scheduler", "operating system"],
    "prompt": ["context", "instruction", "system prompt", "in-context"],
    "tokens": ["token", "tokenization", "context length", "context budget", "budget"],

    # RAG / GraphRAG / LLM / Agentic AI
    "rag": ["retrieval-augmented generation", "retrieval augmented generation", "graphrag", "graph rag", "grounded retrieval", "context retrieval"],
    "graphrag": ["graph rag", "knowledge graph retrieval", "multi-hop retrieval", "community summary", "personalized pagerank"],
    "retrieval": ["semantic search", "hybrid search", "vector search", "dense retrieval", "lexical search", "bm25", "reranking"],
    "embedding": ["embeddings", "vector representation", "dense vector", "sentence embedding", "cosine similarity", "semantic vector"],
    "embeddings": ["embedding", "vector representation", "dense vector", "sentence embedding", "cosine similarity", "semantic vector"],
    "chunking": ["text splitting", "passage segmentation", "sliding window", "document chunk", "chunk size"],
    "reranking": ["cross-encoder", "score fusion", "reciprocal rank fusion", "rrf", "re-ranking"],
    "hallucination": ["confabulation", "ungrounded claim", "fabricated citation", "factual error", "unsupported claim"],
    "grounding": ["evidence-grounded", "citation verification", "provenance", "entailment", "source attribution"],
    "transformer": ["self-attention", "multi-head attention", "encoder", "decoder", "llm"],
    "attention": ["self-attention", "cross-attention", "key-value cache", "kv cache", "softmax"],
    "fine-tuning": ["finetuning", "lora", "qlora", "peft", "adapter", "instruction tuning", "rlhf", "dpo"],
    "finetuning": ["fine-tuning", "lora", "qlora", "peft", "adapter", "instruction tuning", "rlhf", "dpo"],
    "agentic": ["autonomous agent", "tool use", "function calling", "planning", "reflection", "multi-agent"],
    "reflection": ["self-reflection", "episodic memory", "memory consolidation", "synthesized insight"],

    # Genomics / CRISPR / Biology
    "cleavage": ["cut", "double-strand break", "dsb", "unwinding", "r-loop", "nuclease", "catalytic", "break"],
    "kinetics": ["kinetic", "rate", "markov", "transition", "master equation", "ode", "unwinding"],
    "offtarget": ["off-target", "non-specific", "mismatch", "promiscuous", "guide-seq"],
    "off-target": ["offtarget", "non-specific", "mismatch", "promiscuous", "guide-seq"],
    "pam": ["protospacer adjacent motif", "ngg", "nag", "nga", "canonical pam"],
    "chromatin": ["heterochromatin", "epigenetic", "nucleosome", "compaction", "accessibility", "histone"],
    "guide": ["sgrna", "single guide rna", "spacer", "protospacer", "crrna"],
    "thermodynamic": ["nearest-neighbor", "free energy", "binding affinity", "stacking", "enthalpy", "entropy"],
}

INTENT_TERMS: Set[str] = {
    "paper", "author", "authors", "document", "publication", "explicit", "documented",
    "limitation", "limitations", "failure", "failures", "mode", "modes", "constraint", "constraints",
    "bottleneck", "bottlenecks", "challenge", "challenges", "drawback", "drawbacks", "weakness", "weaknesses",
    "tradeoff", "tradeoffs", "trade-off", "trade-offs",
    "evaluation", "evaluations", "experiment", "experiments", "experimental", "result", "results",
    "benchmark", "benchmarks", "accuracy", "performance", "finding", "findings", "metric", "metrics",
    "score", "scores", "empirical",
    "architecture", "architectures", "method", "methods", "methodology", "mechanism", "mechanisms",
    "system", "systems", "model", "models", "approach", "approaches", "pipeline", "framework",
    "component", "components", "module", "modules", "propose", "proposed", "work", "works",
}

UNRELATED_TRIGGERS = ("cake", "recipe", "weather", "sports", "pizza", "cookie", "cupcake", "stock price")
PARAPHRASE_INDICATORS = (
    "swap", "swapping", "transition", "exchange", "traverse",
    "unwind", "cleave", "mitigate", "drift", "overhead", "tradeoff",
)


@dataclass(frozen=True)
class QueryIntent:
    """Structural intent flags derived from a user's research question."""

    is_architecture: bool
    is_limitation: bool
    is_evaluation: bool
    is_author: bool

    @property
    def has_structural_focus(self) -> bool:
        return self.is_architecture or self.is_evaluation or self.is_limitation


def classify_query_intent(q_lower: str) -> QueryIntent:
    """Classify the structural intent of a lowercased query."""
    return QueryIntent(
        is_architecture=any(
            w in q_lower
            for w in ["architecture", "mechanism", "how", "work", "propose", "system", "method", "model", "pipeline", "framework"]
        ),
        is_limitation=any(
            w in q_lower
            for w in ["limitation", "tradeoff", "trade-off", "constraint", "bottleneck", "challenge", "failure", "dropoff", "struggle", "drawback", "weakness"]
        ),
        is_evaluation=any(
            w in q_lower
            for w in ["evaluation", "experiment", "benchmark", "result", "accuracy", "performance"]
        ),
        is_author=any(
            w in q_lower
            for w in ["author", "who wrote", "contributor", "researcher", "affiliation", "wrote"]
        ),
    )


def extract_substantive_terms(text: str) -> List[str]:
    """Extract lowercase query tokens excluding generic research stopwords."""
    return [
        w for w in re.findall(r"\b[a-zA-Z0-9_-]{2,}\b", text.lower())
        if w not in RESEARCH_STOPWORDS
    ]


def stems_match(w1: str, w2: str) -> bool:
    """Check if two words share a common root prefix for robust scientific matching.

    Guards against short prefixes matching unrelated common words or stopwords.
    """
    if w1 == w2:
        return True
    if w1 in RESEARCH_STOPWORDS or w2 in RESEARCH_STOPWORDS:
        return False
    l1, l2 = len(w1), len(w2)
    if l1 < 4 or l2 < 4 or abs(l1 - l2) > 3:
        return False
    min_len = min(l1, l2)
    max_len = max(l1, l2)
    prefix_len = 0
    for c1, c2 in zip(w1, w2):
        if c1 == c2:
            prefix_len += 1
        else:
            break
    if prefix_len >= 5 and (prefix_len / max_len >= 0.70):
        return True
    if prefix_len >= 4 and prefix_len == min_len:
        return True
    return False


def match_term_in_text(
    term: str,
    lower_text: str,
    text_words: Optional[Iterable[str]] = None,
) -> Optional[str]:
    """Return match kind ('exact', 'synonym', or 'stem') if term is grounded in text."""
    if term in lower_text:
        return "exact"
    syns = SCIENTIFIC_SYNONYMS.get(term, [])
    if any(syn in lower_text for syn in syns):
        return "synonym"
    words = text_words if text_words is not None else re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", lower_text)
    if any(stems_match(term, pw) for pw in words):
        return "stem"
    return None
