# 3-Minute Live Hackathon Demonstration Script

**Project:** ResearchGraph AI  
**Challenge:** Research & Knowledge Discovery Agent  
**Goal:** Prove explainable, multi-document research reasoning using Neo4j Knowledge Graph + Google Gemini.

---

## ⏱️ Minute 0:00 - 0:45: The Problem & The Knowledge Graph
- **Action:** Open ResearchGraph AI on the **📊 Research Dashboard**.
- **Talking Points:**
  > "Judges, modern LLMs summarize single papers well, but fail at cross-document reasoning. They hallucinate connections and lose the relationships between methods, limitations, and evidence.
  > Today we introduce **ResearchGraph AI**. We loaded five seminal papers on AI Agent Memory into Neo4j: Generative Agents, MemGPT, HippoRAG, GraphRAG, and A-MEM.
  > Notice our database metrics: 5 papers, 30 authors, 20 concepts, 5 methods, 15 limitations, and over 120 verified semantic relationships."
- **Visual Cue:** Highlight the metric cards and the seeded paper cards with verified arXiv links.

---

## ⏱️ Minute 0:45 - 1:45: Graph Explorer & Connected Reasoning
- **Action:** Switch to **🌐 Knowledge Graph Explorer**.
- **Talking Points:**
  > "Instead of unstructured text chunks, our data is structured as a rich knowledge graph.
  > In this interactive network, you can see how HippoRAG and GraphRAG both leverage knowledge graphs, but for opposite purposes: HippoRAG uses Personalized PageRank for multi-hop associative retrieval, while GraphRAG uses Leiden community detection for global summarization.
  > These are not inferred AI guesses—these are verified graph relationships."
- **Visual Cue:** Pan and hover over the green (Method), purple (Concept), and red (Limitation) nodes.

---

## ⏱️ Minute 1:45 - 2:30: The Core Differentiator — Explainable Assistant
- **Action:** Switch to **🤖 Research Assistant**. Click the 1-click benchmark question:
  `⚖️ MemGPT vs Generative Agents` ("How do MemGPT and Generative Agents approach memory differently?").
  Click **🔍 Analyze & Answer**.
- **Talking Points:**
  > "Now watch our agent answer this cross-paper comparison.
  > Notice the answer does not simply hallucinate summaries: it distinguishes Generative Agents' flat recency-decayed memory stream from MemGPT's OS-style virtual memory paging hierarchy.
  > But here is our core innovation: Look at this panel right below the answer:
  > **'How ResearchGraph Found This Answer'**.
  > These are the exact multi-hop Cypher paths retrieved from Neo4j: Paper → Proposes Method → Has Limitation.
  > We can expand any node to inspect the original excerpt from Section 4.1 of the paper and open the verified arXiv source link."
- **Visual Cue:** Expand the graph traversal nodes and click the source link.

---

## ⏱️ Minute 2:30 - 3:00: Side-by-Side Comparison & Conclusion
- **Action:** Quickly show **⚖️ Research Comparison**.
- **Talking Points:**
  > "Finally, in our Research Comparison matrix, researchers can select any two papers to immediately compare methods, concepts, and explicit limitations side by side.
  > ResearchGraph AI proves that knowledge graphs transform LLMs from confident guessers into verified, explainable research partners. Thank you!"

---

## 🎯 Q&A Preparation: Judge Questions & Answers

### Q1: Why not just use standard Vector RAG with LangChain/LlamaIndex?
**Answer:** Vector RAG relies on semantic text similarity of isolated chunks. If you ask *"Which verified limitations connect these two architectures?"*, vector search often misses the limitation paragraph because the question text doesn't semantically match the failure mode text. Neo4j explicitly traverses the `[:HAS_LIMITATION]` edge from the method node, guaranteeing deterministic, complete retrieval.

### Q2: How does the system handle hallucinations?
**Answer:** Two layers: First, tool inputs and Cypher queries are strictly parameterized templates—the LLM is never given free rein to write arbitrary Cypher or invent facts. Second, our system prompts strictly enforce evidence grounding. If a question is out of scope (e.g. asking for a cake recipe), the agent detects the domain mismatch and explicitly declines to answer rather than hallucinating.
