import time
import concurrent.futures
from typing import Dict, List, Tuple, Any
import numpy as np
from backend.storage import HotStore, WarmStore
from backend.cache import SemanticCache
from backend.router import SemanticRouter, EntityMetadataExtractor, EmbeddingEngine
from backend.compressor import ContextStitcher, PromptCompressor

class RAGPipeline:
    """
    RAG Pipeline Orchestrator.
    Stitches together Semantic Cache, Semantic Router, Hot & Warm Dual Stores,
    Cascade Re-ranking, Context Stitching, LLMLingua Compression, and Telemetry.
    """
    def __init__(self, hot_store: HotStore, warm_store: WarmStore, cache: SemanticCache):
        self.hot_store = hot_store
        self.warm_store = warm_store
        self.cache = cache
        
        self.router = SemanticRouter()
        self.extractor = EntityMetadataExtractor()
        self.embedding_engine = EmbeddingEngine()
        self.stitcher = ContextStitcher()
        self.compressor = PromptCompressor()
        
        # Thread pool for Speculative Prefetching
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)

    def _lexical_similarity(self, query: str, text: str) -> float:
        """
        Fast token-overlap lexical scoring helper (representing BM25).
        """
        q_tokens = set(query.lower().split())
        t_tokens = set(text.lower().split())
        if not q_tokens:
            return 0.0
        intersection = q_tokens.intersection(t_tokens)
        return len(intersection) / len(q_tokens)

    def _run_stage1_reranker(self, query: str, candidates: List[dict]) -> List[dict]:
        """
        Stage 1 Re-ranking: Simulated ONNX MiniLM.
        Filters 100 candidate chunks down to the top 15.
        Uses a fast lexical-semantic alignment heuristic.
        """
        # Score each chunk
        scored = []
        for c in candidates:
            # Lexical score (BM25) combined with vector score
            lex_score = self._lexical_similarity(query, c["text"])
            # Combined fast score
            combined = 0.4 * c["score"] + 0.6 * lex_score
            c_copy = c.copy()
            c_copy["stage1_score"] = combined
            scored.append(c_copy)
            
        # Sort and take top 15
        scored.sort(key=lambda x: x["stage1_score"], reverse=True)
        return scored[:15]

    def _run_stage2_reranker(self, query: str, candidates: List[dict]) -> List[dict]:
        """
        Stage 2 Re-ranking: Simulated Heavy Cross-Encoder.
        Scores only 15 candidate chunks and returns the top 5.
        Uses a deeper sequence alignment heuristic.
        """
        scored = []
        for c in candidates:
            # Heavy alignment (consecutive words / sequence patterns)
            query_words = query.lower().split()
            text_lower = c["text"].lower()
            
            sequence_matches = 0
            for i in range(len(query_words) - 1):
                phrase = f"{query_words[i]} {query_words[i+1]}"
                if phrase in text_lower:
                    sequence_matches += 1.5
                    
            base_score = c.get("stage1_score", c["score"])
            final_score = base_score + (sequence_matches * 0.1)
            
            c_copy = c.copy()
            c_copy["stage2_score"] = final_score
            scored.append(c_copy)
            
        scored.sort(key=lambda x: x["stage2_score"], reverse=True)
        return scored[:5]

    def query(self, tenant_id: str, role: str, query_text: str) -> dict:
        """
        Executes a single RAG query through the high-performance pipeline.
        Logs detailed latency telemetry for each phase.
        """
        telemetry = {}
        start_time = time.perf_counter()
        
        # 1. Generate Embeddings & Check Cache
        cache_check_start = time.perf_counter()
        query_vector = self.embedding_engine.get_embedding(query_text)
        
        cache_payload, cache_hit_type = self.cache.get(tenant_id, role, query_text, query_vector)
        cache_check_time = (time.perf_counter() - cache_check_start) * 1000.0 # ms
        
        telemetry["cache_lookup_ms"] = round(cache_check_time, 2)
        telemetry["cache_hit_type"] = cache_hit_type
        
        if cache_hit_type != "miss":
            total_time = (time.perf_counter() - start_time) * 1000.0
            return {
                "response": cache_payload["response"],
                "citations": cache_payload["citations"],
                "route_taken": "Semantic Cache Hit",
                "telemetry": telemetry,
                "latency_breakdown": {
                    "Cache Check": round(cache_check_time, 2),
                    "Total Pipeline Time": round(total_time, 2)
                },
                "optimizations_used": ["Multi-Tenant Cache (<5ms)"],
                "compression": None
            }
            
        # Cache Miss - Proceed to routing
        # 2. Semantic Routing
        router_start = time.perf_counter()
        route = self.router.classify_query(query_text)
        router_time = (time.perf_counter() - router_start) * 1000.0
        telemetry["routing_ms"] = round(router_time, 2)
        telemetry["route_chosen"] = route
        
        optimizations = []
        retrieved_chunks = []
        short_circuited = False
        fallback_triggered = False
        prefetch_future = None
        
        # 3. Retrieval & Re-ranking Path
        retrieval_start = time.perf_counter()
        
        if route == "Route A":
            # Deterministic / Fact Route
            # Extract filters
            filters = self.extractor.extract_filters(query_text)
            telemetry["extracted_filters"] = filters
            
            # Fetch vectors from Hot Store (up to 15 candidates)
            candidates = self.hot_store.search(query_vector, tenant_id, limit=15)
            
            # Apply hard metadata filtering locally
            filtered_candidates = []
            for c in candidates:
                match = True
                for f_key, f_val in filters.items():
                    c_val = c["metadata"].get(f_key)
                    if c_val and str(c_val).lower() != str(f_val).lower():
                        match = False
                        break
                if match:
                    filtered_candidates.append(c)
                    
            telemetry["fact_candidates_found"] = len(filtered_candidates)
            
            # Fallback Check: If hard filtering yields 0 results, fall back to Route B
            if not filtered_candidates:
                fallback_triggered = True
                route = "Route B"
                telemetry["fallback_triggered"] = True
                optimizations.append("Fallback to Route B (Anti-Silence)")
            else:
                retrieved_chunks = filtered_candidates
                
        # If Route B or Fallback triggered
        if route == "Route B":
            # Conceptual Route
            # Retrieve 100 candidates
            candidates = self.hot_store.search(query_vector, tenant_id, limit=100)
            
            # Check for Dynamic Short-Circuiting (cosine similarity > 0.90)
            if candidates and candidates[0]["score"] > 0.90:
                short_circuited = True
                retrieved_chunks = candidates[:5] # Take top 5 directly
                optimizations.append("Dynamic Search Short-Circuit (Similarity > 0.90)")
            else:
                # Stage 1 ONNX Re-ranking (100 -> 15 chunks)
                s1_start = time.perf_counter()
                top_15 = self._run_stage1_reranker(query_text, candidates)
                s1_time = (time.perf_counter() - s1_start) * 1000.0
                telemetry["rerank_stage1_ms"] = round(s1_time, 2)
                
                # Speculative Document Prefetching
                # Start prefetching parent contexts from SQLite Warm Store in the background
                prefetch_start = time.perf_counter()
                parent_ids_to_prefetch = [c["parent_id"] for c in top_15]
                
                # Trigger async prefetch
                prefetch_future = self.executor.submit(
                    self.warm_store.get_many, parent_ids_to_prefetch
                )
                optimizations.append("Speculative Document Prefetching (Parallel Thread)")
                
                # Stage 2 Heavy Cross-Encoder (15 -> 5 chunks)
                s2_start = time.perf_counter()
                top_5 = self._run_stage2_reranker(query_text, top_15)
                s2_time = (time.perf_counter() - s2_start) * 1000.0
                telemetry["rerank_stage2_ms"] = round(s2_time, 2)
                
                retrieved_chunks = top_5

        # If Route A and not fallback, run Single-Stage Cross-Encoder
        if route == "Route A" and not fallback_triggered:
            # Bypass Stage 1 filter, score immediately (5-15 chunks)
            s2_start = time.perf_counter()
            top_5 = self._run_stage2_reranker(query_text, retrieved_chunks)
            s2_time = (time.perf_counter() - s2_start) * 1000.0
            telemetry["rerank_stage2_ms"] = round(s2_time, 2)
            retrieved_chunks = top_5
            optimizations.append("Bypassed Stage-1 ONNX (Direct Route A Re-rank)")
            
        retrieval_time = (time.perf_counter() - retrieval_start) * 1000.0
        telemetry["retrieval_and_ranking_ms"] = round(retrieval_time, 2)

        # 4. Fetch Parent Context from Warm Store (with prefetch resolution if available)
        fetch_start = time.perf_counter()
        parent_ids = [c["parent_id"] for c in retrieved_chunks]
        
        parent_contents = {}
        if prefetch_future:
            try:
                # Resolve the background prefetch
                parent_contents = prefetch_future.result(timeout=0.1) # should be done already
                prefetch_res_time = (time.perf_counter() - fetch_start) * 1000.0
                telemetry["prefetch_resolve_ms"] = round(prefetch_res_time, 2)
            except Exception as e:
                # Fallback to direct synchronous read
                parent_contents = self.warm_store.get_many(parent_ids)
        else:
            parent_contents = self.warm_store.get_many(parent_ids)
            
        fetch_time = (time.perf_counter() - fetch_start) * 1000.0
        telemetry["warm_db_fetch_ms"] = round(fetch_time, 2)
        
        # 5. Context Stitching & De-duplication
        stitch_start = time.perf_counter()
        stitched_context = self.stitcher.stitch_chunks(parent_contents, parent_ids)
        stitch_time = (time.perf_counter() - stitch_start) * 1000.0
        telemetry["context_stitch_ms"] = round(stitch_time, 2)
        
        # 6. Context Compression (Route B only)
        compression_data = None
        compressed_context = stitched_context
        
        if route == "Route B" and not short_circuited:
            compress_start = time.perf_counter()
            compressed_context, comp_stats = self.compressor.compress(stitched_context, target_ratio=0.45)
            compress_time = (time.perf_counter() - compress_start) * 1000.0
            telemetry["context_compression_ms"] = round(compress_time, 2)
            compression_data = comp_stats
            optimizations.append("LLMLingua-2 Prompt Compression (45% shrink)")
        else:
            telemetry["context_compression_ms"] = 0.0

        # Construct final payload for LLM Generation
        pipeline_total_ms = (time.perf_counter() - start_time) * 1000.0
        telemetry["pipeline_total_ms"] = round(pipeline_total_ms, 2)
        
        latency_breakdown = {
            "Cache Check": round(cache_check_time, 2),
            "Routing": round(router_time, 2),
            "Retrieval & Re-rank": round(retrieval_time, 2),
            "Warm DB Fetch": round(fetch_time, 2),
            "Stitching": round(stitch_time, 2),
            "Prompt Compression": round(telemetry["context_compression_ms"], 2)
        }
        
        return {
            "query": query_text,
            "route_taken": route,
            "retrieved_chunks": retrieved_chunks,
            "context_prompt": compressed_context,
            "telemetry": telemetry,
            "latency_breakdown": latency_breakdown,
            "optimizations_used": optimizations,
            "compression": compression_data,
            "query_vector": query_vector.tolist()
        }
