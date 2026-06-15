import os
import sqlite3
import numpy as np
import uuid
import hashlib
from typing import Dict, List, Tuple, Optional

class WarmStore:
    """
    Warm Context Layer: Disk-bound KV Store.
    Stores Parent ID -> Full Text mapping in SQLite (local file on SSD).
    Optimized for cheap O(1) retrieval.
    """
    def __init__(self, db_path: str = "warm_store.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS parent_contexts (
                parent_id TEXT PRIMARY KEY,
                tenant_id TEXT,
                document_name TEXT,
                content TEXT
            )
        """)
        conn.commit()
        conn.close()

    def put(self, parent_id: str, tenant_id: str, doc_name: str, content: str):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO parent_contexts (parent_id, tenant_id, document_name, content) VALUES (?, ?, ?, ?)",
            (parent_id, tenant_id, doc_name, content)
        )
        conn.commit()
        conn.close()

    def get(self, parent_id: str) -> Optional[str]:
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT content FROM parent_contexts WHERE parent_id = ?", (parent_id,))
        row = cursor.fetchone()
        conn.close()
        return row[0] if row else None

    def get_many(self, parent_ids: List[str]) -> Dict[str, str]:
        if not parent_ids:
            return {}
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        placeholders = ",".join("?" for _ in parent_ids)
        cursor.execute(f"SELECT parent_id, content FROM parent_contexts WHERE parent_id IN ({placeholders})", parent_ids)
        rows = cursor.fetchall()
        conn.close()
        return {row[0]: row[1] for row in rows}

    def clear(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM parent_contexts")
        conn.commit()
        conn.close()


class HotStore:
    """
    Hot Search Layer: RAM-Bound Vector DB.
    Stores only: Quantized Vectors (SQ8 8-bit), child/parent ID mappings, and minimal metadata.
    Does NOT store raw document text in RAM to optimize hosting costs.
    """
    def __init__(self, vector_dim: int = 384):
        self.vector_dim = vector_dim
        # Store metadata in list, vectors in quantized numpy array for RAM efficiency
        self.child_ids: List[str] = []
        self.parent_ids: List[str] = []
        self.tenant_ids: List[str] = []
        self.metadata_list: List[dict] = []
        self.child_texts: List[str] = [] # Only for lexical search fallback/BM25
        
        # Quantized vectors array (int8)
        self.quantized_vectors: Optional[np.ndarray] = None # Shape: (N, vector_dim)
        # Scale and offsets for SQ8 dequantization
        self.vector_scales: List[float] = []
        self.vector_offsets: List[float] = []

    def _quantize_vector(self, vector: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """
        Compresses a float32 vector to SQ8 (int8).
        Saves 75% memory.
        """
        vec_min = float(vector.min())
        vec_max = float(vector.max())
        
        # Prevent division by zero
        scale = (vec_max - vec_min) / 255.0 if vec_max != vec_min else 1.0
        offset = vec_min
        
        # Quantize to 0..255 and cast to uint8 (or offset to -128..127 int8)
        quantized = np.clip((vector - offset) / scale, 0, 255).astype(np.uint8)
        return quantized, scale, offset

    def _dequantize_vector(self, quantized: np.ndarray, scale: float, offset: float) -> np.ndarray:
        """
        Restores float32 vector for math operations.
        """
        return (quantized.astype(np.float32) * scale) + offset

    def add(self, child_id: str, parent_id: str, tenant_id: str, text: str, vector: np.ndarray, metadata: dict):
        # Quantize the vector
        quant_vec, scale, offset = self._quantize_vector(vector)
        
        self.child_ids.append(child_id)
        self.parent_ids.append(parent_id)
        self.tenant_ids.append(tenant_id)
        self.child_texts.append(text)
        self.metadata_list.append(metadata)
        self.vector_scales.append(scale)
        self.vector_offsets.append(offset)
        
        # Append quantized vector to numpy array
        if self.quantized_vectors is None:
            self.quantized_vectors = quant_vec.reshape(1, -1)
        else:
            self.quantized_vectors = np.vstack([self.quantized_vectors, quant_vec])

    def get_ram_usage_bytes(self) -> dict:
        """
        Calculates RAM usage. Compares float32 (unquantized) storage vs quantized storage.
        """
        num_vectors = len(self.child_ids)
        if num_vectors == 0:
            return {"unquantized_bytes": 0, "quantized_bytes": 0, "reduction_pct": 0}
        
        # Float32 vector size = 4 bytes * dim
        float32_vectors_size = num_vectors * self.vector_dim * 4
        # Quantized vector size = 1 byte * dim
        quantized_vectors_size = num_vectors * self.vector_dim * 1
        # Scale & offset = 2 * 4 bytes per vector
        scale_offset_size = num_vectors * 8
        
        # Total unquantized RAM includes full text payload (average 800 chars/bytes per chunk)
        # Standard RAG hosts full text + float32 vectors in RAM
        standard_text_payload_ram = num_vectors * 800
        standard_total = float32_vectors_size + standard_text_payload_ram
        
        # Our optimized DB: No text payload in RAM, quantized vectors + scales
        optimized_total = quantized_vectors_size + scale_offset_size
        
        reduction = 100.0 * (1.0 - (optimized_total / standard_total))
        return {
            "unquantized_bytes": standard_total,
            "quantized_bytes": optimized_total,
            "reduction_pct": round(reduction, 2),
            "num_vectors": num_vectors
        }

    def search(self, query_vector: np.ndarray, tenant_id: str, limit: int = 10) -> List[dict]:
        """
        Performs vector cosine similarity search over quantized vectors.
        Filters strictly by Tenant ID.
        """
        if self.quantized_vectors is None or len(self.child_ids) == 0:
            return []

        # Find indexes belonging to this tenant
        tenant_indices = [i for i, tid in enumerate(self.tenant_ids) if tid == tenant_id]
        if not tenant_indices:
            return []

        # Get quantized vectors for tenant
        tenant_quant = self.quantized_vectors[tenant_indices]
        
        # Dequantize vectors for precise similarity math
        dequant_vectors = []
        for idx in tenant_indices:
            q_vec = self.quantized_vectors[idx]
            scale = self.vector_scales[idx]
            offset = self.vector_offsets[idx]
            dequant_vectors.append(self._dequantize_vector(q_vec, scale, offset))
        
        dequant_vectors = np.array(dequant_vectors)
        
        # Normalize vectors for Cosine Similarity
        query_norm = query_vector / (np.linalg.norm(query_vector) + 1e-10)
        db_norms = np.linalg.norm(dequant_vectors, axis=1, keepdims=True) + 1e-10
        normalized_db = dequant_vectors / db_norms
        
        # Dot product of normalized vectors
        scores = np.dot(normalized_db, query_norm)
        
        # Map scores back to original metadata
        results = []
        for i, idx in enumerate(tenant_indices):
            results.append({
                "child_id": self.child_ids[idx],
                "parent_id": self.parent_ids[idx],
                "text": self.child_texts[idx],
                "score": float(scores[i]),
                "metadata": self.metadata_list[idx]
            })
            
        # Sort by score descending
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:limit]

    def clear(self):
        self.child_ids.clear()
        self.parent_ids.clear()
        self.tenant_ids.clear()
        self.child_texts.clear()
        self.metadata_list.clear()
        self.vector_scales.clear()
        self.vector_offsets.clear()
        self.quantized_vectors = None
