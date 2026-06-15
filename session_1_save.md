# System Design Synthesis: High-Performance Gen AI Architecture
**Session 1 Progress & Architectural Ledger**

This document records the exact state of our collaborative system design synthesis. We are co-designing a Retrieval-Augmented Generation (RAG) system that delivers **financial-grade accuracy** and **real-time speed (sub-second latency)**.

---

## 🏛️ Approved Architectural Decisions

### Pillar 1: The Input, Routing & Filtering Layer
To balance precise numeric/fact lookup with open-ended conceptual reasoning, we have established a **Dynamic Routing** strategy:

```
                         +-----------------------+
                         |      User Query       |
                         +-----------+-----------+
                                     |
                                     v
                         +-----------------------+
                         |    Semantic Router    |
                         +-----/----------- \----+
                              /              \
         (Deterministic / Fact Lookup)        (Conceptual / Reasoning)
                            /                  \
                           v                    v
               +-----------------------+    +-----------------------+
               |  Metadata Extraction  |    |  Pure Hybrid Search   |
               |     (Hard Filter)     |    |  (Vector + BM25)      |
               +-----------+-----------+    +-----------+-----------+
                           |                            |
                           v                            |
               +-----------------------+                |
               | Hard-Filtered Search  |                |
               +-----------+-----------+                |
                           |                            |
               (If 0 results, Fallback)                 |
                           \                            /
                            \                          /
                             v                        v
                         +--------------------------------+
                         |     Retrieval & Re-ranking     |
                         |     (Debating Session 2)       |
                         +--------------------------------+
```

* **The Semantic Router:** A highly lightweight classification layer using a fast bi-encoder (e.g., Semantic Router framework) to immediately classify the query intent.
* **Deterministic/Fact Route (Route A):** Used for exact queries (e.g., finance numbers, specific years). Uses fast entity extraction to apply a hard metadata filter.
  * *Robustness Check:* If the hard filter returns 0 results due to a typo or extractor error, the system automatically falls back to Route B to prevent "catastrophic silence."
* **Conceptual/Reasoning Route (Route B):** Used for broad, open-ended questions. Uses **Soft Filtering / Score Boosting** rather than hard SQL exclusions. Chunks matching potential metadata are boosted (e.g., score * 1.2), but all chunks remain eligible, preserving full cross-document reasoning.

---

## ⚖️ Ongoing Debate (To Resume in Session 2)

### Topic: Solving the Re-ranking Latency Bottleneck
We are debating how to rank 50–100 retrieved documents efficiently down to the top 5–10 for the LLM without adding a 200–500ms latency penalty.

#### Option A: Two-Stage Cascade Re-ranking
* **How it works:** Vector + Keyword search retrieves 100 chunks -> A tiny, ONNX-optimized distilled model (e.g., `MiniLM-L6-v2`) filters it to 15 chunks (takes ~20ms) -> A heavy Cross-Encoder scores only those 15 chunks (takes ~25ms).
* **Latency:** ~60ms total.
* **Pros:** Highly practical, runs on low-cost standard servers, easy model swapping.
* **Cons:** Higher structural complexity (maintaining multiple sequential models).

#### Option B: Late Interaction Models (ColBERTv2 + PLAID)
* **How it works:** Bypasses traditional single-vector embedding. It embeds *every word* in a document. Search uses a fast "MaxSim" matrix multiplication at retrieval time to rank and search in one single step.
* **Latency:** ~30ms total.
* **Pros:** Extremely fast, superb precision on exact names, dates, and numbers.
* **Cons:** Extremely high memory (RAM) and storage requirement (10x-30x more expensive to scale).

---

## 📋 Session 2 Kickoff Agenda
1. **Choose or Hybridize:** Decide on Cascade Re-ranking vs. ColBERTv2 (or a hybrid where Route A uses ColBERTv2 and Route B uses Cascade).
2. **Design the Ingestion Pipeline:** Discuss chunking strategies (semantic chunking, parent-child chunking) to optimize data formatting before it ever gets searched.
3. **Drafting Level 0 & Level 1 DFDs:** Begin rendering formal Mermaid data flow diagrams based on our final choices.
