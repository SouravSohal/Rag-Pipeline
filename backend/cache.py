import hashlib
import time
import numpy as np
from typing import Dict, List, Tuple, Optional

class SemanticCache:
    """
    Multi-Tenant Semantic Cache Layer.
    Bypasses retrieval, re-ranking, and LLM inference for redundant/semantically similar queries.
    Uses: SHA256(Tenant ID + User Role + Normalized Query Text) for absolute key checks,
    and a local vector cache for similarity check > 0.96.
    """
    def __init__(self, similarity_threshold: float = 0.96):
        self.similarity_threshold = similarity_threshold
        # Absolute cache: exact SHA256 hash -> payload
        self.exact_cache: Dict[str, dict] = {}
        
        # Semantic cache: list of records for vector similarity lookup
        # Each record: { tenant_id, role, query_text, query_vector, response, citations, timestamp }
        self.semantic_records: List[dict] = []

    def _hash_key(self, tenant_id: str, role: str, query_text: str) -> str:
        """
        Secure hash key generation preventing cross-tenant information leaks.
        """
        normalized = query_text.strip().lower()
        payload = f"{tenant_id}:{role}:{normalized}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, tenant_id: str, role: str, query_text: str, query_vector: np.ndarray) -> Tuple[Optional[dict], str]:
        """
        Checks cache for exact hash matches (<1ms) or semantic similarity matches (>0.96 threshold) (<5ms).
        Returns (result_payload, "hit_type") where hit_type can be "exact", "semantic", or "miss".
        """
        # 1. Check Exact Hash Match
        exact_key = self._hash_key(tenant_id, role, query_text)
        if exact_key in self.exact_cache:
            record = self.exact_cache[exact_key]
            # Check TTL (e.g. 24 hours = 86400s)
            if time.time() - record["timestamp"] < 86400:
                return record["payload"], "exact"
            else:
                # Expired
                del self.exact_cache[exact_key]

        # 2. Check Semantic Similarity Match within same Tenant & Role
        tenant_records = [r for r in self.semantic_records if r["tenant_id"] == tenant_id and r["role"] == role]
        if not tenant_records:
            return None, "miss"

        # Calculate cosine similarity against all cached query vectors
        cached_vectors = np.array([r["query_vector"] for r in tenant_records])
        
        # Normalize
        q_norm = query_vector / (np.linalg.norm(query_vector) + 1e-10)
        c_norms = np.linalg.norm(cached_vectors, axis=1, keepdims=True) + 1e-10
        normalized_cached = cached_vectors / c_norms
        
        similarities = np.dot(normalized_cached, q_norm)
        max_idx = int(np.argmax(similarities))
        max_similarity = float(similarities[max_idx])

        if max_similarity >= self.similarity_threshold:
            matched_record = tenant_records[max_idx]
            # Write to exact cache for next time to save vector math
            payload = {
                "response": matched_record["response"],
                "citations": matched_record["citations"],
                "similarity_score": max_similarity
            }
            self.exact_cache[exact_key] = {
                "timestamp": time.time(),
                "payload": payload
            }
            return payload, "semantic"

        return None, "miss"

    def put(self, tenant_id: str, role: str, query_text: str, query_vector: np.ndarray, response: str, citations: List[str]):
        """
        Saves query and response to both exact and semantic cache.
        """
        payload = {
            "response": response,
            "citations": citations,
            "similarity_score": 1.0
        }
        exact_key = self._hash_key(tenant_id, role, query_text)
        self.exact_cache[exact_key] = {
            "timestamp": time.time(),
            "payload": payload
        }
        
        # Check if query is already present in semantic records
        already_cached = False
        for record in self.semantic_records:
            if record["tenant_id"] == tenant_id and record["role"] == role and record["query_text"].strip().lower() == query_text.strip().lower():
                record["response"] = response
                record["citations"] = citations
                record["query_vector"] = query_vector
                record["timestamp"] = time.time()
                already_cached = True
                break
        
        if not already_cached:
            self.semantic_records.append({
                "tenant_id": tenant_id,
                "role": role,
                "query_text": query_text,
                "query_vector": query_vector,
                "response": response,
                "citations": citations,
                "timestamp": time.time()
            })

    def clear(self):
        self.exact_cache.clear()
        self.semantic_records.clear()
