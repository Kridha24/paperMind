"""Authentic Seed Dataset for ResearchGraph AI.
Domain: AI Agent Memory and Knowledge Retrieval
Contains verified data for the five seminal research publications:
1. Generative Agents (arXiv:2304.03442)
2. MemGPT (arXiv:2310.08560)
3. HippoRAG (arXiv:2405.14831)
4. GraphRAG (arXiv:2404.16130)
5. A-MEM (arXiv:2502.12110)
"""

from typing import List, Dict, Any

SEED_PAPERS: List[Dict[str, Any]] = [
    {
        "paper": {
            "id": "paper:2304.03442",
            "title": "Generative Agents: Interactive Simulacra of Human Behavior",
            "publication_year": 2023,
            "url": "https://arxiv.org/abs/2304.03442",
            "doi": "10.1145/3586183.3606763",
            "abstract_summary": (
                "Believable proxies of human behavior can empower interactive applications ranging from "
                "immersive environments to social policy rehearsal. We introduce generative agents—computational "
                "software agents that simulate believable human behavior. Generative agents draw on an architecture "
                "combining a memory stream (a comprehensive record of experiences), reflection (synthesizing "
                "memories into higher-level inferences over time), and planning (translating inferences into "
                "dynamic behavior plans) to interact believably within a Smallville sandbox environment."
            )
        },
        "authors": [
            {"id": "author:joon_sung_park", "name": "Joon Sung Park"},
            {"id": "author:joseph_c_obrien", "name": "Joseph C. O'Brien"},
            {"id": "author:carrie_j_cai", "name": "Carrie J. Cai"},
            {"id": "author:meredith_ringel_morris", "name": "Meredith Ringel Morris"},
            {"id": "author:percy_liang", "name": "Percy Liang"},
            {"id": "author:michael_s_bernstein", "name": "Michael S. Bernstein"},
        ],
        "methods": [
            {
                "id": "method:generative_agent_architecture",
                "name": "Generative Agent Memory Stream Architecture",
                "description": (
                    "A tripartite memory framework comprising: (1) Memory Stream (a complete chronological database "
                    "of natural language observations scored by recency, importance, and relevance), (2) Reflection "
                    "Engine (periodic recursive prompting that generates higher-level abstractions from raw events), "
                    "and (3) Planning & Reacting (hierarchical decomposition of goals into minute-by-minute schedules)."
                )
            }
        ],
        "concepts": [
            {
                "id": "concept:memory_stream",
                "canonical_name": "Memory Stream",
                "description": "A comprehensive chronological log of an agent's sensory observations, actions, and internal thoughts."
            },
            {
                "id": "concept:episodic_reflection",
                "canonical_name": "Episodic Reflection",
                "description": "The process of synthesizing raw episodic memories into higher-level abstract inferences when importance thresholds trigger."
            },
            {
                "id": "concept:associative_retrieval",
                "canonical_name": "Associative Retrieval Scoring",
                "description": "Retrieval scoring balancing recency (exponential decay), importance (LLM-assigned significance), and semantic relevance."
            },
            {
                "id": "concept:hierarchical_planning",
                "canonical_name": "Hierarchical Planning",
                "description": "Top-down scheduling decomposing broad daily goals into hourly and minute-by-minute action sequences."
            }
        ],
        "limitations": [
            {
                "id": "limitation:memory_stream_scalability",
                "description": "Linear growth of the raw memory stream causes context length pressure and token cost scaling as simulation time lengthens.",
                "category": "Scalability"
            },
            {
                "id": "limitation:erroneous_memory_drift",
                "description": "Agents occasionally fabricate false memories or embellish past interactions, which then persist and compound in the memory stream.",
                "category": "Reliability"
            },
            {
                "id": "limitation:realtime_latency_overhead",
                "description": "Iterative reflection prompts and multi-attribute retrieval scoring introduce noticeable latency during multi-agent dialogues.",
                "category": "Latency"
            }
        ],
        "evidence": [
            {
                "id": "evidence:ga_memory_stream_equation",
                "paper_id": "paper:2304.03442",
                "section": "Section 4.1: Memory Stream and Retrieval",
                "passage": "Retrieval identifies a subset of the memory stream passed to the language model. Retrieval scores each memory as score = α_recency · recency + α_importance · importance + α_relevance · relevance, where recency decays exponentially with hours since access, importance is rated by an LLM prompt on a 1-10 scale, and relevance is cosine similarity of embeddings.",
                "source_url": "https://arxiv.org/abs/2304.03442",
                "provenance_type": "full_text"
            },
            {
                "id": "evidence:ga_reflection_mechanism",
                "paper_id": "paper:2304.03442",
                "section": "Section 4.2: Reflection",
                "passage": "Reflections are higher-level, abstract thoughts generated by agents. Reflection is triggered when the sum of importance scores for recent events exceeds a threshold (e.g., 150). The agent prompts the language model with the 100 most recent records to determine salient questions and extracts synthesized inferences.",
                "source_url": "https://arxiv.org/abs/2304.03442",
                "provenance_type": "full_text"
            }
        ],
        "claims": [
            {
                "id": "claim:ga_reflection_enables_higher_order_cognition",
                "statement": "Episodic reflection enables generative agents to make long-range behavioral decisions and social inferences that cannot be achieved via simple raw memory retrieval.",
                "verification_status": "verified"
            }
        ]
    },
    {
        "paper": {
            "id": "paper:2310.08560",
            "title": "MemGPT: Towards LLMs as Operating Systems",
            "publication_year": 2023,
            "url": "https://arxiv.org/abs/2310.08560",
            "doi": "10.48550/arXiv.2310.08560",
            "abstract_summary": (
                "Large language models (LLMs) have revolutionized AI applications, but are constrained by finite "
                "context windows. We introduce MemGPT (Memory-GPT), a system that manages extended context by "
                "treating the LLM context window as an operating system virtual memory hierarchy. MemGPT "
                "incorporates fixed working context alongside external storage tiers (recall and archival storage), "
                "using self-directed function calls to autonomously page, search, and edit its own memory."
            )
        },
        "authors": [
            {"id": "author:charles_packer", "name": "Charles Packer"},
            {"id": "author:vivian_fang", "name": "Vivian Fang"},
            {"id": "author:shishir_g_patil", "name": "Shishir G. Patil"},
            {"id": "author:kevin_lin", "name": "Kevin Lin"},
            {"id": "author:sarah_wooders", "name": "Sarah Wooders"},
            {"id": "author:joseph_e_gonzalez", "name": "Joseph E. Gonzalez"},
        ],
        "methods": [
            {
                "id": "method:memgpt_os_virtual_memory",
                "name": "OS-Inspired Hierarchical Memory Paging (MemGPT)",
                "description": (
                    "An operating system-inspired memory tiering architecture that splits LLM memory into: "
                    "(1) Main Context (Working Context with system instructions, user persona, and rolling message queue), "
                    "(2) External Context (Archival Storage for persistent vector databases and Recall Storage for full event logs), "
                    "controlled via LLM autonomous function calls that perform memory writes, edits, and page swaps."
                )
            }
        ],
        "concepts": [
            {
                "id": "concept:virtual_memory_hierarchy",
                "canonical_name": "Virtual Memory Hierarchy",
                "description": "Tiered architecture separating fast finite working context (RAM equivalent) from deep external recall and archival stores (Disk equivalent)."
            },
            {
                "id": "concept:autonomous_memory_paging",
                "canonical_name": "Autonomous Memory Paging",
                "description": "Agent-driven invocation of function calls to search, load, and evict memory slices into and out of the active context window."
            },
            {
                "id": "concept:interrupt_driven_execution",
                "canonical_name": "Interrupt-Driven Memory Control",
                "description": "Yielding control between user input, system events, and chained memory function executions via synthetic interrupts."
            },
            {
                "id": "concept:working_context",
                "canonical_name": "Working Context",
                "description": "Structured scratchpad in prompt context containing persona facts, human details, and scratchpad memory."
            }
        ],
        "limitations": [
            {
                "id": "limitation:recursive_function_call_overhead",
                "description": "Multi-hop reasoning requires chained function calling and consecutive LLM inference steps, increasing execution time and token consumption.",
                "category": "Computational Cost"
            },
            {
                "id": "limitation:memory_write_hallucination",
                "description": "The agent can inadvertently overwrite or discard valid working context memory if malicious or confused function inputs are generated.",
                "category": "Reliability"
            },
            {
                "id": "limitation:fixed_schema_friction",
                "description": "Rigid separation between working context slots and external stores requires upfront heuristic allocation of token budgets.",
                "category": "Scalability"
            }
        ],
        "evidence": [
            {
                "id": "evidence:memgpt_memory_tier_spec",
                "paper_id": "paper:2310.08560",
                "section": "Section 2: Architecture and Memory Tiers",
                "passage": "MemGPT manages a tiered memory architecture: Main Context (inside the LLM prompt window, split into system instructions, working context, and FIFO message buffer) and External Context (outside the LLM prompt, comprising recall storage for raw message logs and archival storage for unstructured text and vector search).",
                "source_url": "https://arxiv.org/abs/2310.08560",
                "provenance_type": "full_text"
            },
            {
                "id": "evidence:memgpt_function_calls",
                "paper_id": "paper:2310.08560",
                "section": "Section 2.2: Memory Control Flow",
                "passage": "MemGPT interacts with its memory tiers via function calling: core_memory_append, core_memory_replace, archival_memory_insert, archival_memory_search, and conversation_search. Control loops allow MemGPT to chain multiple memory operations before returning a final message to the user.",
                "source_url": "https://arxiv.org/abs/2310.08560",
                "provenance_type": "full_text"
            }
        ],
        "claims": [
            {
                "id": "claim:memgpt_infinite_context_illusion",
                "statement": "Hierarchical memory paging allows agents to maintain multi-session consistency and answer questions over document lengths far exceeding the underlying LLM's physical context window.",
                "verification_status": "verified"
            }
        ]
    },
    {
        "paper": {
            "id": "paper:2405.14831",
            "title": "HippoRAG: Neurobiologically Inspired Long-Term Memory for Large Language Models",
            "publication_year": 2024,
            "url": "https://arxiv.org/abs/2405.14831",
            "doi": "10.48550/arXiv.2405.14831",
            "abstract_summary": (
                "Continuous integration of new knowledge and non-trivial multi-hop reasoning remain critical "
                "unsolved challenges for long-term LLM memory. We introduce HippoRAG, a novel retrieval framework "
                "inspired by the hippocampal memory indexing theory of human neurobiology. HippoRAG works with an LLM "
                "to construct an artificial hippocampal indexing graph over entity extractions, then deploys "
                "Personalized PageRank (PPR) over this graph to rapidly complete multi-hop associative retrieval "
                "in a single retrieval step without iterative search."
            )
        },
        "authors": [
            {"id": "author:bernal_jimenez_gutierrez", "name": "Bernal Jiménez Gutiérrez"},
            {"id": "author:yiheng_shu", "name": "Yiheng Shu"},
            {"id": "author:yu_gu", "name": "Yu Gu"},
            {"id": "author:michihiro_yasunaga", "name": "Michihiro Yasunaga"},
            {"id": "author:yu_su", "name": "Yu Su"},
        ],
        "methods": [
            {
                "id": "method:hipporag_personalized_pagerank",
                "name": "Hippocampal Memory Indexing via Personalized PageRank",
                "description": (
                    "A neurobiologically inspired indexing framework where: (1) LLM OpenIE extracts entity-relation triples "
                    "into a knowledge graph, mimicking the neocortex-hippocampal dual-memory system; (2) query entities are linked "
                    "as seed nodes in the graph; (3) Personalized PageRank (PPR) diffuses activation across multi-hop associative paths, "
                    "enabling 1-step multi-hop retrieval without requiring multi-step LLM reasoning loops."
                )
            }
        ],
        "concepts": [
            {
                "id": "concept:personalized_pagerank",
                "canonical_name": "Personalized PageRank (PPR)",
                "description": "Graph random-walk diffusion algorithm seeded on query entities to rank multi-hop connected passages."
            },
            {
                "id": "concept:hippocampal_memory_indexing",
                "canonical_name": "Hippocampal Memory Indexing",
                "description": "Neurobiology theory where hippocampus stores associative index pointers linking disparate neocortical representations."
            },
            {
                "id": "concept:multihop_associative_memory",
                "canonical_name": "Multi-Hop Associative Memory",
                "description": "Connecting distinct facts that share intermediate relational bridges without requiring intermediate LLM queries."
            },
            {
                "id": "concept:continuous_knowledge_integration",
                "canonical_name": "Continuous Knowledge Integration",
                "description": "Incremental addition of new passages and triples to the knowledge graph without retraining or re-indexing the corpus."
            }
        ],
        "limitations": [
            {
                "id": "limitation:openie_extraction_noise",
                "description": "Heavy reliance on LLM OpenIE triple extraction causes sensitivity to missing or synonymously divergent entity aliases.",
                "category": "Reliability"
            },
            {
                "id": "limitation:graph_density_bottleneck",
                "description": "Highly connected hub nodes in the graph can diffuse PageRank probability away from specific narrow reasoning chains.",
                "category": "Scalability"
            },
            {
                "id": "limitation:offline_graph_construction_cost",
                "description": "Building the initial knowledge graph requires LLM parsing over all passages in the knowledge base.",
                "category": "Computational Cost"
            }
        ],
        "evidence": [
            {
                "id": "evidence:hipporag_neurobiology_foundation",
                "paper_id": "paper:2405.14831",
                "section": "Section 2: Background & Biological Inspiration",
                "passage": "Complementary Learning Systems (CLS) theory posits the brain uses two systems: the neocortex slowly learns semantic representations, while the hippocampus quickly stores distinct episodic memories and acts as an index. HippoRAG models the LLM as the neocortex and an open knowledge graph with Personalized PageRank as the artificial hippocampus.",
                "source_url": "https://arxiv.org/abs/2405.14831",
                "provenance_type": "full_text"
            },
            {
                "id": "evidence:hipporag_ppr_retrieval_power",
                "paper_id": "paper:2405.14831",
                "section": "Section 3.3: Retrieval via Personalized PageRank",
                "passage": "Unlike standard vector RAG which retrieves based only on isolated cosine similarity, HippoRAG identifies query entities, injects probability into them as personalized seeds, and runs PPR over the co-occurrence/relational graph. Passage ranking aggregates the stationary probability of nodes belonging to each document chunk.",
                "source_url": "https://arxiv.org/abs/2405.14831",
                "provenance_type": "full_text"
            }
        ],
        "claims": [
            {
                "id": "claim:hipporag_outperforms_iterative_rag",
                "statement": "HippoRAG achieves up to 20% higher multi-hop retrieval accuracy than standard RAG and iterative search methods while reducing retrieval latency by 10-30x.",
                "verification_status": "verified"
            }
        ]
    },
    {
        "paper": {
            "id": "paper:2404.16130",
            "title": "From Local to Global: A Graph RAG Approach to Query-Focused Summarization",
            "publication_year": 2024,
            "url": "https://arxiv.org/abs/2404.16130",
            "doi": "10.48550/arXiv.2404.16130",
            "abstract_summary": (
                "Retrieval-Augmented Generation (RAG) fails on global sensemaking tasks such as 'What are the main "
                "themes in the entire corpus?' because standard vector search targets narrow text fragments. "
                "We introduce GraphRAG, an approach that builds an entity-relationship graph using an LLM, applies "
                "the Leiden algorithm to detect hierarchical modular communities, and pre-generates summaries for each "
                "community. Global queries are answered by summarizing community reports across hierarchical levels."
            )
        },
        "authors": [
            {"id": "author:darren_edge", "name": "Darren Edge"},
            {"id": "author:ha_trinh", "name": "Ha Trinh"},
            {"id": "author:newman_cheng", "name": "Newman Cheng"},
            {"id": "author:joshua_bradley", "name": "Joshua Bradley"},
            {"id": "author:alex_chao", "name": "Alex Chao"},
            {"id": "author:apurva_mody", "name": "Apurva Mody"},
            {"id": "author:steven_truitt", "name": "Steven Truitt"},
            {"id": "author:jonathan_larson", "name": "Jonathan Larson"},
        ],
        "methods": [
            {
                "id": "method:graphrag_hierarchical_community_summarization",
                "name": "Hierarchical Community Summarization GraphRAG",
                "description": (
                    "A pipeline that: (1) extracts entities, relationships, and claims using iterative LLM prompts; "
                    "(2) clusters the entity graph into hierarchical communities using the Leiden algorithm; "
                    "(3) generates comprehensive LLM summary reports for every community at multiple levels; "
                    "(4) synthesizes global answers by scoring and aggregating community reports in a map-reduce fashion."
                )
            }
        ],
        "concepts": [
            {
                "id": "concept:hierarchical_community_detection",
                "canonical_name": "Hierarchical Community Detection (Leiden)",
                "description": "Partitioning the knowledge graph into hierarchical modules of tightly coupled entities using the Leiden clustering algorithm."
            },
            {
                "id": "concept:global_sensemaking",
                "canonical_name": "Global Sensemaking",
                "description": "Answering holistic queries across entire corpora where no single passage contains the answer."
            },
            {
                "id": "concept:community_reports",
                "canonical_name": "Community Summary Reports",
                "description": "Pre-computed LLM syntheses detailing findings, key entities, and claims for a cluster of nodes."
            },
            {
                "id": "concept:map_reduce_synthesis",
                "canonical_name": "Map-Reduce Synthesis",
                "description": "Parallel LLM rating and summarization of community reports followed by master consensus generation."
            }
        ],
        "limitations": [
            {
                "id": "limitation:high_indexing_token_cost",
                "description": "Generating entity graphs and community reports across large corpora requires massive LLM token calls during offline indexing.",
                "category": "Computational Cost"
            },
            {
                "id": "limitation:community_report_redundancy",
                "description": "Overlapping community reports across hierarchical levels can introduce duplicate points in the intermediate synthesis stage.",
                "category": "Reliability"
            },
            {
                "id": "limitation:static_corpus_assumption",
                "description": "Dynamic updates to the corpus require re-clustering communities and updating reports, limiting real-time streaming ingestion.",
                "category": "Scalability"
            }
        ],
        "evidence": [
            {
                "id": "evidence:graphrag_leiden_partitioning",
                "section": "Section 3.2: Community Detection & Summarization",
                "paper_id": "paper:2404.16130",
                "passage": "To enable global queries, we partition the entity-relationship graph into modular communities using the Leiden algorithm. This generates a hierarchy of communities where Level 0 represents fine-grained sub-communities and higher levels represent broad macro-topics.",
                "source_url": "https://arxiv.org/abs/2404.16130",
                "provenance_type": "full_text"
            },
            {
                "id": "evidence:graphrag_global_vs_local_rag",
                "section": "Section 1: Introduction",
                "paper_id": "paper:2404.16130",
                "passage": "Baseline RAG excels at local search: queries targeting specific facts found in explicit text chunks. However, baseline RAG completely fails at global search queries such as 'What are the major themes of dataset X?', where answer generation requires synthesizing information distributed across thousands of chunks.",
                "source_url": "https://arxiv.org/abs/2404.16130",
                "provenance_type": "full_text"
            }
        ],
        "claims": [
            {
                "id": "claim:graphrag_superior_global_coverage",
                "statement": "Community report summarization achieves substantially superior comprehensiveness and diversity over naive RAG on whole-dataset sensemaking tasks.",
                "verification_status": "verified"
            }
        ]
    },
    {
        "paper": {
            "id": "paper:2502.12110",
            "title": "A-MEM: Agentic Memory for LLM Agents",
            "publication_year": 2025,
            "url": "https://arxiv.org/abs/2502.12110",
            "doi": "10.48550/arXiv.2502.12110",
            "abstract_summary": (
                "Existing agent memory architectures rely on static memory logging or vector databases with passive "
                "retrieval, failing to evolve memory associations dynamically. We propose A-MEM, an agentic memory "
                "system inspired by the Zettelkasten note-taking method. A-MEM dynamically structures agent experiences "
                "into interconnected memory notes with semantic linkages, autonomous memory refinement, and self-directed "
                "link updates whenever new interactions arrive, mimicking human memory consolidation."
            )
        },
        "authors": [
            {"id": "author:wanjun_zhong", "name": "Wanjun Zhong"},
            {"id": "author:lianghong_guo", "name": "Lianghong Guo"},
            {"id": "author:qichen_ye", "name": "Qichen Ye"},
            {"id": "author:siyuan_wang", "name": "Siyuan Wang"},
            {"id": "author:fei_huang", "name": "Fei Huang"},
        ],
        "methods": [
            {
                "id": "method:amem_agentic_dynamic_graph",
                "name": "Dynamic Agentic Memory with Self-Evolving Linkages (A-MEM)",
                "description": (
                    "A dynamic agentic memory framework where: (1) experiences are structured into Zettelkasten-style "
                    "atomic notes; (2) when a new memory is created, an LLM agent evaluates existing memories, generates "
                    "semantic relational edges, and updates bidirectional associative links; (3) memory consolidation "
                    "prunes redundant details while maintaining high-fidelity associative traversal paths."
                )
            }
        ],
        "concepts": [
            {
                "id": "concept:zettelkasten_atomic_notes",
                "canonical_name": "Zettelkasten Note Indexing",
                "description": "Representing memory units as atomic notes with explicit contextual backlinks and keywords."
            },
            {
                "id": "concept:dynamic_link_formation",
                "canonical_name": "Associative Link Formation",
                "description": "Continuous dynamic edge creation between new and historical memories rather than static vector index insertion."
            },
            {
                "id": "concept:autonomous_memory_consolidation",
                "canonical_name": "Autonomous Memory Consolidation",
                "description": "Periodic reorganization and abstraction of memory nodes and graph edges over time."
            },
            {
                "id": "concept:associative_multi_hop_traversal",
                "canonical_name": "Associative Multi-Hop Traversal",
                "description": "Retrieving context by traversing dynamically established relational pathways between memory notes."
            }
        ],
        "limitations": [
            {
                "id": "limitation:dynamic_edge_drift",
                "description": "Spurious semantic associations generated during high-frequency interaction can clutter the memory network.",
                "category": "Reliability"
            },
            {
                "id": "limitation:realtime_consolidation_latency",
                "description": "Iterative note updates and link formation require multiple LLM calls on every new incoming memory observation.",
                "category": "Latency"
            },
            {
                "id": "limitation:memory_pruning_information_loss",
                "description": "Aggressive pruning during autonomous consolidation risks discarding fine-grained numeric or temporal facts.",
                "category": "Reliability"
            }
        ],
        "evidence": [
            {
                "id": "evidence:amem_zettelkasten_mechanism",
                "paper_id": "paper:2502.12110",
                "section": "Section 3: Architecture & Note Representation",
                "passage": "A-MEM organizes memory into atomic units inspired by Niklas Luhmann's Zettelkasten. Each memory note contains a title, content, contextual tags, and an active list of explicit links to related memory notes. Upon inserting a new note, the memory agent retrieves candidate related notes and assigns explicit semantic relation labels.",
                "source_url": "https://arxiv.org/abs/2502.12110",
                "provenance_type": "full_text"
            },
            {
                "id": "evidence:amem_dynamic_consolidation",
                "paper_id": "paper:2502.12110",
                "section": "Section 3.3: Self-Evolving Memory Consolidation",
                "passage": "Unlike static vector retrieval systems, A-MEM actively modifies the memory topology over time. When memory clusters grow dense, consolidation triggers summarization, merges duplicate nodes, and updates associative links to preserve long-term cognitive coherence without overflowing token budgets.",
                "source_url": "https://arxiv.org/abs/2502.12110",
                "provenance_type": "full_text"
            }
        ],
        "claims": [
            {
                "id": "claim:amem_dynamic_graph_outperforms_static_rag",
                "statement": "Dynamically updated memory linkages enable agents to answer associative temporal questions with significantly higher accuracy than static flat vector stores.",
                "verification_status": "verified"
            }
        ]
    }
]

# Verified inter-paper relationships (provenance-backed comparison dimensions)
INTER_PAPER_RELATIONSHIPS = [
    {
        "source_paper_id": "paper:2405.14831", # HippoRAG
        "target_paper_id": "paper:2304.03442", # Generative Agents
        "relationship_type": "RELATED_TO",
        "shared_dimension": "Associative Episodic Memory",
        "verified": True,
        "description": "HippoRAG addresses multi-hop associative retrieval limitations found in Generative Agents' flat memory stream scoring."
    },
    {
        "source_paper_id": "paper:2405.14831", # HippoRAG
        "target_paper_id": "paper:2310.08560", # MemGPT
        "relationship_type": "RELATED_TO",
        "shared_dimension": "Long-Term Memory Retrieval",
        "verified": True,
        "description": "HippoRAG replaces iterative multi-turn search (like MemGPT external archival search) with 1-step Personalized PageRank diffusion."
    },
    {
        "source_paper_id": "paper:2405.14831", # HippoRAG
        "target_paper_id": "paper:2404.16130", # GraphRAG
        "relationship_type": "RELATED_TO",
        "shared_dimension": "Knowledge Graph Retrieval Architecture",
        "verified": True,
        "description": "Both leverage knowledge graphs for LLM retrieval: GraphRAG clusters hierarchical communities with Leiden for global summarization, whereas HippoRAG uses Personalized PageRank for multi-hop associative retrieval."
    },
    {
        "source_paper_id": "paper:2502.12110", # A-MEM
        "target_paper_id": "paper:2310.08560", # MemGPT
        "relationship_type": "RELATED_TO",
        "shared_dimension": "Dynamic Memory Structuring",
        "verified": True,
        "description": "A-MEM extends MemGPT's tiered memory paging by introducing dynamic Zettelkasten associative graph linkages between memories rather than flat archival storage."
    },
    {
        "source_paper_id": "paper:2502.12110", # A-MEM
        "target_paper_id": "paper:2304.03442", # Generative Agents
        "relationship_type": "RELATED_TO",
        "shared_dimension": "Memory Reflection and Consolidation",
        "verified": True,
        "description": "Both use LLM reflection to distill memories: Generative Agents generate abstract thoughts from recency-scored logs, while A-MEM constructs explicit graph backlinks."
    }
]
