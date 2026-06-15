# 🗺️ RAG Architecture: Level-0/1 DFDs & Sequence Diagrams
**Visual Specifications & System Flows (Mermaid.js)**

This document provides a set of highly detailed system design diagrams for our high-performance, cost-optimized RAG system. These diagrams are written in standard Mermaid.js syntax and will render natively inside the Markdown File Preview of your IDE.

---

## 🌐 1. Level 0 Data Flow Diagram (Context Diagram)
The Level 0 DFD defines the boundary of the RAG system, mapping the high-level inputs, outputs, and external actors.

```mermaid
graph LR
    %% External Entities
    User((User / Client))
    Admin((System Admin / Creator))
    
    %% Main System Process
    RAG["[Process 0.0] \n High-Performance \n RAG System"]
    
    %% Ingestion Sources
    DocSource["[External] \n Document Source \n (PDF, HTML, Docs)"]

    %% Data Flows
    Admin -->|Uploads / Triggers Ingestion| RAG
    DocSource -->|Raw Document Streams| RAG
    
    User -->|1. Submit Query| RAG
    RAG -->|2. Streamed Structured Answer| User
    RAG -->|3. Source Citations & References| User
    
    %% Styling
    style RAG fill:#efebe9,stroke:#5d4037,stroke-width:3px;
    style User fill:#e1f5fe,stroke:#039be5,stroke-width:2px;
    style Admin fill:#e1f5fe,stroke:#039be5,stroke-width:2px;
    style DocSource fill:#f1f8e9,stroke:#558b2f,stroke-width:2px;
```

---

## ⚙️ 2. Level 1 Data Flow Diagram (Detailed Processes & Data Stores)
The Level 1 DFD decomposes the system into isolated sub-processes, showing exactly how data is routed, stored, and compiled.

```mermaid
graph TD
    %% External Actor
    User((User / Client))
    DocProvider[("Asynchronous Ingestion\nSource")]

    %% Processes
    P1["[Process 1.0]\nIngestion Engine"]
    P2["[Process 2.0]\nSemantic Cache Check"]
    P3["[Process 3.0]\nQuery Router"]
    P4["[Process 4.0]\nRoute A:\nDeterministic Search"]
    P5["[Process 5.0]\nRoute B:\nCascade Retrieval"]
    P6["[Process 6.0]\nContext Assembler\n& Compressor"]
    P7["[Process 7.0]\nvLLM Generation"]

    %% Data Stores
    DS_Cache[("DS-1: Semantic Cache\n[Redis / RAM - <5ms]")]
    DS_Hot[("DS-2: 'Hot' Search Layer\n[Qdrant / Quantized Vectors - RAM]")]
    DS_Warm[("DS-3: 'Warm' Context Layer\n[RocksDB / KV Text Store - NVMe SSD]")]

    %% Ingestion Pipeline Flow
    DocProvider -->|Raw Files| P1
    P1 -->|1. Quantized Vectors + Metadata| DS_Hot
    P1 -->|2. Raw Parent Texts| DS_Warm

    %% Query Pipeline Flow
    User -->|1. Submit Query| P2
    P2 -->|2. Check Similarity| DS_Cache
    DS_Cache -->|3a. Cache Hit [Instant Answer]| User
    
    %% Cache Miss Path
    P2 -->|3b. Cache Miss| P3
    
    %% Routing Paths
    P3 -->|4a. Deterministic Route| P4
    P3 -->|4b. Conceptual Route| P5
    
    %% Search & Retrieval Processes
    P4 -->|5a. Hard Metadata Filter Query| DS_Hot
    P5 -->|5b. Soft Hybrid Query| DS_Hot
    
    DS_Hot -->|6a. 5-15 Candidates| P4
    DS_Hot -->|6b. 100 Candidates| P5
    
    %% Merging to Assembler
    P4 -->|7a. Top Candidates| P6
    P5 -->|7b. Top Candidates (Cascade Scored)| P6
    
    %% Assembler Fetching Raw Text
    P6 -->|8a. Fetch Parent IDs| DS_Warm
    DS_Warm -->|8b. Return Raw Contexts| P6
    
    %% Assembly and Compression
    P6 -->|9. Stitched & Compressed Prompt| P7
    P7 -->|10. Stream Generated Answer| User
    
    %% Cache Writeback
    P7 -.->|11. Cache Successful Output| DS_Cache

    %% Styling
    classDef proc fill:#e1f5fe,stroke:#039be5,stroke-width:2px;
    classDef store fill:#efebe9,stroke:#5d4037,stroke-width:2px;
    classDef actor fill:#fff9c4,stroke:#fbc02d,stroke-width:2px;
    
    class P1,P2,P3,P4,P5,P6,P7 proc;
    class DS_Cache,DS_Hot,DS_Warm store;
    class User,DocProvider actor;
```

---

## ⏱️ 3. End-to-End Query-Response Sequence Diagram
This diagram maps out the temporal flow of a single query, emphasizing asynchronous execution, cache checks, and internal API interactions.

```mermaid
sequenceDiagram
    autonumber
    actor User as Client / User
    participant SC as Semantic Cache (RAM)
    participant SR as Semantic Router
    participant DB_Hot as Hot Search DB (Qdrant)
    participant CE as Cascade & Cross-Encoder
    participant DB_Warm as Warm KV Store (SSD)
    participant LLM as vLLM Gen-Engine
    
    %% Cache Check Step
    User->>SC: Submit Query (Tenant ID + Normalized Text)
    alt Cache Hit (similarity > 0.96)
        SC-->>User: Stream Cached Answer + Citations (<5ms)
    else Cache Miss
        SC-->>User: Cache Miss Acknowledged
        
        %% Routing Step
        User->>SR: Route Query
        SR-->>SR: Classify Query (Facts vs. Concepts)
        
        alt Route A: Deterministic Fact Route
            SR->>DB_Hot: Hard Metadata Filter Query (5-15 candidate chunks)
            DB_Hot-->>CE: Output Tiny Candidate Pool
            CE->>CE: Single-Stage Heavy Cross-Encoder scoring (~25ms)
        else Route B: Conceptual Synthesis Route
            SR->>DB_Hot: Hybrid Query (Dense Vector + BM25 Lexical) (100 candidate chunks)
            DB_Hot-->>CE: Output Large Candidate Pool
            CE->>CE: Stage-1: ONNX MiniLM Filter (100 -> 15 chunks, ~20ms)
            
            %% Speculative Prefetch Triggered
            par Speculative Prefetching
                CE->>DB_Warm: Prefetch Parent texts for Top-15 in parallel
            and Stage-2 Scoring
                CE->>CE: Stage-2: Heavy Cross-Encoder scoring (15 -> 5 chunks, ~25ms)
            end
        end
        
        %% Context Assembly & Compression
        CE->>DB_Warm: Fetch/Stitch Selected Parent Contexts
        DB_Warm-->>CE: Return stitched clean Markdown
        CE->>CE: Apply LLMLingua-2 Prompt Compression (30-50% shrink, ~5-10ms)
        
        %% Generation
        CE->>LLM: Send Compressed Prompt (vLLM cached prefix)
        LLM-->>User: Stream generated answer + source links (~80-100 tokens/sec)
        
        %% Cache write back
        opt Async Cache Populating
            LLM->>SC: Save formatted answer with query signature
        end
    end
```

---

## 📥 4. Asynchronous Ingestion & Document Pipeline
Details the pipeline that updates our databases from unstructured documents without blocking user queries.

```mermaid
graph TD
    %% Raw Data
    Raw[("Raw Documents \n (PDF, HTML, Docx, CSV)")]

    %% Processing Sub-steps
    Parser["[Step 1] Layout-Preserving Parser"]
    Splitter["[Step 2] Paragraph-Aligned Hierarchical Splitter"]
    Metadata["[Step 3] Dynamic Entity & Date Extractor"]
    
    %% Dual paths
    Vectors["[Step 4a] Late Chunking Embedding (Dense Vectors)"]
    TextStorage["[Step 4b] Parent Text Key-Value Map"]
    
    %% Target Stores
    Qdrant[("RAM: Qdrant Index \n (Quantized SQ8 Vectors \n + Child/Parent Mapping \n + Metadata Filters)")]
    RocksDB[("SSD: NVMe KV Store \n (RocksDB / LevelDB)")]

    %% Process flow
    Raw --> Parser
    Parser -->|Clean Markdown Tables/Texts| Splitter
    Splitter -->|Generates Parent Chunks [800-1000t] \n & Child Chunks [150-200t]| Metadata
    
    %% Splitting into Dual Paths
    Metadata -->|Child texts| Vectors
    Metadata -->|Parent text & IDs| TextStorage
    
    %% Database commits
    Vectors -->|1536-dim SQ8 Vectors| Qdrant
    TextStorage -->|Parent ID -> Full text mapping| RocksDB

    %% Styling
    style Raw fill:#fff9c4,stroke:#fbc02d,stroke-width:2px;
    style Parser fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px;
    style Splitter fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px;
    style Metadata fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px;
    style Vectors fill:#e1f5fe,stroke:#039be5,stroke-width:2px;
    style TextStorage fill:#e1f5fe,stroke:#039be5,stroke-width:2px;
    style Qdrant fill:#efebe9,stroke:#5d4037,stroke-width:2px;
    style RocksDB fill:#efebe9,stroke:#5d4037,stroke-width:2px;
```

---

### 🎨 Visual Theme Key
- 🟦 **Blue Process Boxes:** Represent synchronous runtime tasks and algorithms executed within sub-second latencies.
- 🟫 **Brown Cylinders / Data Stores:** Core persistence systems optimized for different hardware boundaries (RAM vs. NVMe SSDs).
- 🟩 **Green / Active Ingestion Steps:** Offline processes mapping unstructured inputs to production assets.
- 🟨 **Yellow External Actors:** External entities supplying input queries or ingestion documents.
