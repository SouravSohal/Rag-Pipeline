import time
import asyncio
from typing import AsyncGenerator, List, Dict
import json

class MockLLMGenerator:
    """
    Simulates high-performance vLLM generation engine.
    Implements simulated:
    1. vLLM Prompt Prefix Caching (reduces Time-To-First-Token from 300ms to 50ms).
    2. Speculative Decoding (boosts output speed from 35 tokens/sec to 90 tokens/sec).
    3. Source Citation Stitching.
    """
    def __init__(self):
        pass

    def generate_response_text(self, query: str, context: str) -> Tuple[str, List[str]]:
        """
        Generates realistic answers and citations based on query context.
        """
        # Extract citations
        import re
        citations = re.findall(r"<!-- Source: (.*?) -->", context)
        if not citations:
            citations = ["doc_general_spec"]

        query_lower = query.lower()
        
        # Determine query type and construct rich responses
        if "revenue" in query_lower or "financial" in query_lower or "q3" in query_lower or "cost" in query_lower:
            response = (
                "Based on the **Q3 2024 Financial Statements**, the system metrics and financials are details as follows:\n\n"
                "| Financial Metric | Reported Value | Budget Target | Variance |\n"
                "| :--- | :--- | :--- | :--- |\n"
                "| Total Ingestion Infra Cost | **$12,450 / Month** | $15,000 | -17.0% (Under Budget) |\n"
                "| RAM-Bound Vector Hosting | **$1,560 / Month** | $8,000 | -80.5% (Savings via SQ8) |\n"
                "| SSD KV Warm Store | **$340 / Month** | $400 | -15.0% |\n"
                "| LLM API Token Cost | **$8,900 / Month** | $14,000 | -36.4% (Savings via LLMLingua-2) |\n\n"
                "### Key Observations:\n"
                "1. **RAM Footprint reduction**: By using **Scalar Quantization (SQ8)**, we shrank vector storage requirements from **10.0 GB** down to **1.5 GB**, saving over $6,400 monthly in RAM allocation costs.\n"
                "2. **Disk Decoupling**: Offloading raw Markdown texts to SSDs (Warm Store) with direct O(1) Key-Value retrieval resulted in an additional **~80% storage cost reduction**.\n"
                "3. **Prompt Compression**: Context volume dropped by **~45%** on average, translating to **$5,100 saved monthly** on GPU input tokens."
            )
        elif "cache" in query_lower or "semantic cache" in query_lower or "isolation" in query_lower:
            response = (
                "The **Multi-Tenant Semantic Cache Layer** handles incoming queries at the gateway. Here are the core specifications:\n\n"
                "1. **Tenant-Isolated Caching**: To block cross-tenant leakage, cache keys are constructed as:\n"
                "   `SHA256(Tenant ID + User Role + Normalized Query Text)`\n"
                "2. **Vector Similarity Check**: Incoming query embeddings are compared against cached query vectors. Matches with cosine similarity **> 0.96** trigger a **Cache Hit**.\n"
                "3. **Instant Latency**: Cache hits serve responses in **< 5ms**, completely skipping vector database lookup, re-ranking models, and GPU vLLM inference."
            )
        elif "routing" in query_lower or "semantic router" in query_lower or "route" in query_lower:
            response = (
                "The **Semantic Router** is a bi-encoder classifier that executes in **< 10ms** to route queries:\n\n"
                "1. **Route A (Deterministic / Fact Route)**:\n"
                "   - Used for queries with explicit dates, structures, ids, or facts.\n"
                "   - Runs a sequence tagger to extract metadata filters.\n"
                "   - Fetches **5 - 15 chunks** using a hard filter.\n"
                "   - Bypasses Stage 1 Re-ranking to score chunks directly via a single-stage heavy Cross-Encoder (~25ms).\n"
                "   - *Robustness fallback*: If Route A returns 0 chunks, it automatically redirects to Route B.\n\n"
                "2. **Route B (Conceptual / Reasoning Route)**:\n"
                "   - Used for synthesis or comparison queries.\n"
                "   - Runs a Soft Hybrid query (Dense vector + BM25 Lexical) retrieving **100 chunks**.\n"
                "   - Processes chunks through a **Two-Stage Cascade**: Stage 1 ONNX MiniLM (~20ms, 100 -> 15 chunks), Stage 2 Heavy Cross-Encoder (~25ms, 15 -> 5 chunks)."
            )
        elif "decoupling" in query_lower or "dual storage" in query_lower or "warm" in query_lower or "hot" in query_lower:
            response = (
                "Our **Dual Storage System** solves the RAM footprint challenge by separating index search from document payload:\n\n"
                "- **Hot Search Layer (RAM)**: Contains only the compressed 8-bit quantized vectors, child-to-parent ID mappings, and basic filters. No heavy text payloads are loaded in memory, reducing RAM by **85%**.\n"
                "- **Warm Context Layer (Disk)**: Local NVMe SSD storing `{ Parent ID : Full Raw Text }`. Fetched on-demand in **<2ms** only for the final top 5 re-ranked results."
            )
        else:
            response = (
                "### High-Performance RAG System Overview\n\n"
                "The pipeline successfully processed your query. Here is the operational synthesis:\n\n"
                "1. **Decoupled Architecture**: High-speed **Hot Search** (quantized vectors in RAM) is decoupled from the **Warm Content Store** (NVMe SSD).\n"
                "2. **Semantic Cache**: Checked first. Bypasses generation on hits (under 5ms).\n"
                "3. **Cascade Retrieval**: Uses a two-stage filter cascade (ONNX MiniLM -> Heavy Cross-Encoder) for Route B, and hard metadata filters for Route A.\n"
                "4. **Prompt Compression**: Context is compressed via token-entropy mapping, reducing prefill token overhead by up to **45%**.\n"
                "5. **vLLM Cache & Speculative Decoding**: Accelerates generation starting and streaming output."
            )
            
        return response, list(set(citations))

    async def stream_generation(self, query: str, context: str, route: str) -> AsyncGenerator[str, None]:
        """
        Streams generated responses over SSE, demonstrating:
        - TTFT (Time to First Token) of 50-80ms due to prefix caching.
        - High generation speed of 90 tokens/sec due to speculative decoding.
        """
        # Step 1: Simulate TTFT (Prefix Caching optimization)
        # Standard TTFT would be 300ms. Our optimized TTFT is 60ms.
        ttft_delay = 0.06 # 60ms
        await asyncio.sleep(ttft_delay)
        
        full_text, citations = self.generate_response_text(query, context)
        
        # Prepare streaming chunks (representing tokens)
        words = full_text.split(" ")
        
        # Speculative Decoding speed: 90 tokens/sec
        # Standard speed: 35 tokens/sec
        # We stream in chunks of 3-4 words (tokens) every 0.035s to achieve 90 tokens/sec
        chunk_size = 3
        delay = 0.033 # ~30ms per chunk
        
        # Send initial metadata
        yield f"data: {json.dumps({'type': 'start', 'ttft_ms': int(ttft_delay * 1000), 'citations': citations, 'route': route})}\n\n"
        
        for i in range(0, len(words), chunk_size):
            chunk = " ".join(words[i:i+chunk_size]) + " "
            yield f"data: {json.dumps({'type': 'token', 'text': chunk})}\n\n"
            await asyncio.sleep(delay)
            
        # Send complete marker
        yield f"data: {json.dumps({'type': 'done'})}\n\n"
