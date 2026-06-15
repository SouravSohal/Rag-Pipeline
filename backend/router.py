import re
import numpy as np
from typing import Dict, List, Tuple, Any

class EmbeddingEngine:
    """
    Lightweight, high-performance offline embedding generator.
    Generates 384-dimensional unit vectors representing the semantic/lexical context.
    Ensures zero-network dependency and <1ms latency, while supporting actual vector math.
    """
    def __init__(self, vector_dim: int = 384):
        self.vector_dim = vector_dim

    def get_embedding(self, text: str) -> np.ndarray:
        """
        Generates a deterministic unit vector from text using n-gram hashing.
        Perfect for local demonstration with zero library overhead.
        """
        vec = np.zeros(self.vector_dim, dtype=np.float32)
        words = re.findall(r'\w+', text.lower())
        if not words:
            # Return random unit vector
            vec[0] = 1.0
            return vec
            
        # Accumulate hash weights
        for word in words:
            # Hash word into vector slots
            for offset in range(3): # 3 n-grams per word
                h = hash(word + str(offset))
                index = abs(h) % self.vector_dim
                # Pseudo-random float [-1.0, 1.0] from hash
                val = ((h % 2000) - 1000) / 1000.0
                vec[index] += val
                
        # Add L2 normalization to make it a unit vector
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        else:
            vec[0] = 1.0
        return vec


class SemanticRouter:
    """
    Classifies incoming queries into Route A (Deterministic/Fact) or Route B (Conceptual/Reasoning).
    Runs in <10ms.
    """
    def __init__(self):
        # Keywords indicating deterministic facts
        self.fact_indicators = [
            r"\b(what was|what is|show|get|find|list|extract)\b.*\b(revenue|date|cost|number|id|amount|price|quarter|q1|q2|q3|q4|year|202\d|version|ratio|percentage|percent)\b",
            r"\b(who|when|where|how much|how many)\b",
            r"\b(exact|specific|code|uuid|id|doc_id|tenant_id)\b",
            r"\b(release date|version number|build)\b"
        ]
        
    def classify_query(self, query_text: str) -> str:
        """
        Determines the query route: 'Route A' (Deterministic) or 'Route B' (Conceptual).
        """
        normalized = query_text.lower().strip()
        
        # Check against fact regexes
        for pattern in self.fact_indicators:
            if re.search(pattern, normalized):
                return "Route A"
                
        # Default route is Route B (Conceptual/Synthesis)
        return "Route B"


class EntityMetadataExtractor:
    """
    Helper to extract filter keys and values from query text for Route A.
    """
    def __init__(self):
        pass

    def extract_filters(self, query_text: str) -> Dict[str, Any]:
        """
        Extracts metadata keys (like year, quarter, status, doc_type) from text.
        """
        filters = {}
        normalized = query_text.lower()
        
        # Extract years (e.g. 2024, 2025, 2026)
        year_match = re.search(r"\b(202\d)\b", normalized)
        if year_match:
            filters["year"] = year_match.group(1)
            
        # Extract quarters (e.g. Q1, Q2, Q3, Q4)
        quarter_match = re.search(r"\b(q[1-4])\b", normalized)
        if quarter_match:
            filters["quarter"] = quarter_match.group(1).upper()
            
        # Extract doc categories
        if "financial" in normalized or "revenue" in normalized or "cost" in normalized:
            filters["category"] = "finance"
        elif "architecture" in normalized or "rag" in normalized or "system" in normalized:
            filters["category"] = "architecture"
        elif "uav" in normalized or "drone" in normalized or "detector" in normalized:
            filters["category"] = "uav"
            
        return filters
