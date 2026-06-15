import os
import uuid
import numpy as np
from fastapi import FastAPI, Request, HTTPException, File, UploadFile, Form
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
from typing import Optional, List, Dict
import uvicorn
import json
import asyncio

# Import our backend components
from backend.storage import HotStore, WarmStore
from backend.cache import SemanticCache
from backend.pipeline import RAGPipeline
from backend.generator import MockLLMGenerator
from backend.router import EmbeddingEngine
from backend.parser import DocumentParser

app = FastAPI(title="High-Performance RAG Telemetry Server")

# Global Instances
db_path = "warm_store.db"
warm_store = WarmStore(db_path=db_path)
hot_store = HotStore(vector_dim=384)
semantic_cache = SemanticCache(similarity_threshold=0.96)
pipeline = RAGPipeline(hot_store=hot_store, warm_store=warm_store, cache=semantic_cache)
generator = MockLLMGenerator()
embedding_engine = EmbeddingEngine(vector_dim=384)
document_parser = DocumentParser()

# Default Ingestion Documents (Representing our specs)
DEFAULT_DOCS = [
    {
        "doc_name": "q3_2024_financials.md",
        "tenant_id": "tenant_alpha",
        "paragraphs": [
            "The Q3 2024 Financial Statements indicate outstanding performance. The total ingestion infrastructure cost was recorded at $12,450 per Month, which is significantly under the planned budget of $15,000.",
            "RAM-Bound Vector Database Hosting costs dropped dramatically to $1,560 per Month. This represents an 80.5% savings compared to the standard $8,000 budget, made possible by implementing 8-bit Scalar Quantization (SQ8) to shrink memory allocations.",
            "The local SSD-bound Warm KV Store (RocksDB-backed context layer) cost only $340 per Month, maintaining O(1) retrieval speeds with near-zero memory footprint.",
            "LLM API Token Cost was recorded at $8,900 per Month. This is a 36.4% reduction from the $14,000 target, driven by LLMLingua-2 context prompt compression which slashed context volume by 45%."
        ]
    },
    {
        "doc_name": "multi_tenant_cache_specs.md",
        "tenant_id": "tenant_alpha",
        "paragraphs": [
            "The Multi-Tenant Semantic Cache Layer is deployed at the absolute front of the RAG pipeline. It handles query intercepts in under 5ms, avoiding expensive downstream calculations on redundant requests.",
            "To prevent cross-tenant data leaks and maintain strict security borders, cache keys are securely generated as a SHA256 hash of Tenant ID plus User Role plus Normalized Query Text.",
            "A local in-memory vector index evaluates semantic query similarity. Incoming queries with a cosine similarity score of greater than 0.96 against a cached signature trigger an instant cache hit, streaming the cached answer immediately."
        ]
    },
    {
        "doc_name": "routing_and_retrieval_layer.md",
        "tenant_id": "tenant_alpha",
        "paragraphs": [
            "The Semantic Router uses a bi-encoder classifier that evaluates query intent in under 10ms. It directs queries along two distinct execution tracks: Route A and Route B.",
            "Route A is the Deterministic Fact Route. It is selected for queries requesting precise numbers, dates, version codes, or database IDs. It runs a fast metadata tagger to extract filters and applies a hard filter to retrieve 5 to 15 chunks, bypassing Stage 1 re-ranking.",
            "Route B is the Conceptual synthesis route. It retrieves 100 chunks using a soft Hybrid Search (Dense vector + Lexical BM25). It uses a Two-Stage Cascade: Stage 1 ONNX MiniLM filters down to 15 chunks, and Stage 2 Heavy Cross-Encoder scores them down to 5.",
            "A critical robustness check is built into Route A: if the hard metadata filter returns exactly 0 chunks due to spelling variants or tag mismatches, the pipeline triggers a fallback and redirects to Route B automatically to prevent empty responses."
        ]
    },
    {
        "doc_name": "dual_storage_architecture.md",
        "tenant_id": "tenant_alpha",
        "paragraphs": [
            "The Decoupled Dual Storage architecture splits search index metadata from the raw document content to slash hosting costs.",
            "The Hot Search Layer sits in RAM and hosts only the 8-bit Scalar Quantized vectors, child IDs, parent IDs, and minimal metadata filters. This reduces RAM footprint by 85%.",
            "The Warm Context Layer sits on cheap NVMe SSDs and stores only the Parent ID to Full Raw Text mapping. Full text is fetched in under 2ms only for the top 5 re-ranked results."
        ]
    }
]

def ingest_document(tenant_id: str, doc_name: str, paragraphs: List[str]):
    """
    Ingests a document by chunking into Parent paragraphs, splitting into Child sentences,
    generating vector embeddings, and storing in Hot (RAM) and Warm (Disk) databases.
    """
    for p_idx, p_text in enumerate(paragraphs):
        parent_id = f"parent_{doc_name.split('.')[0]}_{p_idx}_{uuid.uuid4().hex[:6]}"
        
        # 1. Store Parent context in Warm Store (Disk SQLite)
        warm_store.put(parent_id, tenant_id, doc_name, p_text)
        
        # 2. Split into child chunks (sentences or small structures)
        # Using basic sentence splitting
        sentences = [s.strip() for s in p_text.split(".") if len(s.strip()) > 8]
        if not sentences:
            sentences = [p_text]
            
        for c_idx, s_text in enumerate(sentences):
            child_id = f"child_{parent_id}_{c_idx}"
            
            # Generate embedding vector
            vector = embedding_engine.get_embedding(s_text)
            
            # Metadata for filters
            metadata = {
                "doc_name": doc_name,
                "paragraph_index": p_idx,
                "child_index": c_idx
            }
            # Add dates/quarters for Route A filters
            if "2024" in s_text or "q3" in s_text.lower():
                metadata["year"] = "2024"
                metadata["quarter"] = "Q3"
            if "financial" in doc_name:
                metadata["category"] = "finance"
            elif "cache" in doc_name:
                metadata["category"] = "architecture"
            
            # Store child chunk and vector in Hot Store (RAM)
            hot_store.add(
                child_id=child_id,
                parent_id=parent_id,
                tenant_id=tenant_id,
                text=s_text,
                vector=vector,
                metadata=metadata
            )

@app.on_event("startup")
def startup_event():
    # Ingest default corpus
    reset_database()

def reset_database():
    warm_store.clear()
    hot_store.clear()
    semantic_cache.clear()
    for doc in DEFAULT_DOCS:
        ingest_document(
            tenant_id=doc["tenant_id"],
            doc_name=doc["doc_name"],
            paragraphs=doc["paragraphs"]
        )

# API Models
class QueryRequest(BaseModel):
    query: str
    tenant_id: str = "tenant_alpha"
    role: str = "viewer"

class IngestRequest(BaseModel):
    doc_name: str
    tenant_id: str = "tenant_alpha"
    content: str # Raw text, split by newlines for paragraphs

# Endpoints
@app.get("/", response_class=HTMLResponse)
def get_dashboard():
    # Read frontend template
    frontend_path = os.path.join(os.path.dirname(__file__), "frontend", "index.html")
    if os.path.exists(frontend_path):
        with open(frontend_path, "r", encoding="utf-8") as f:
            return f.read()
    return "Frontend template not found. Please verify project structure."

@app.post("/api/query")
def post_query(req: QueryRequest):
    try:
        result = pipeline.query(req.tenant_id, req.role, req.query)
        # Add generated preview synchronously
        if result["route_taken"] != "Semantic Cache Hit":
            text, citations = generator.generate_response_text(req.query, result["context_prompt"])
            result["response"] = text
            result["citations"] = citations
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/stream")
def get_stream(query: str, tenant_id: str = "tenant_alpha", role: str = "viewer"):
    try:
        # Run pipeline first to get context
        pipeline_res = pipeline.query(tenant_id, role, query)
        
        # If cache hit, we stream the response instantly
        if pipeline_res["route_taken"] == "Semantic Cache Hit":
            async def cache_stream():
                # Yield details as SSE
                yield f"data: {json.dumps({'type': 'start', 'ttft_ms': 2, 'citations': pipeline_res['citations'], 'route': 'Semantic Cache Hit'})}\n\n"
                # Stream words
                words = pipeline_res["response"].split(" ")
                for word in words:
                    yield f"data: {json.dumps({'type': 'token', 'text': word + ' '})}\n\n"
                    await asyncio.sleep(0.01)
                yield f"data: {json.dumps({'type': 'done'})}\n\n"
            return StreamingResponse(cache_stream(), media_type="text/event-stream")
            
        # Cache miss, stream with simulated speculative decoding
        context = pipeline_res["context_prompt"]
        route = pipeline_res["route_taken"]
        
        # Save cache asynchronously at the end
        async def response_stream():
            # Keep track of tokens to populate cache at done
            full_response_parts = []
            
            # Stream SSE from our generator
            async for chunk in generator.stream_generation(query, context, route):
                yield chunk
                
                # Cache populating hook
                if "token" in chunk:
                    try:
                        data = json.loads(chunk.replace("data: ", "").strip())
                        full_response_parts.append(data["text"])
                    except:
                        pass
                        
            # Cache writeback
            full_text = "".join(full_response_parts)
            if full_text:
                q_vec = np.array(pipeline_res["query_vector"])
                citations = list(set(pipeline_res.get("citations", ["doc_spec"])))
                semantic_cache.put(tenant_id, role, query, q_vec, full_text, citations)

        return StreamingResponse(response_stream(), media_type="text/event-stream")
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/telemetry")
def get_telemetry():
    ram_stats = hot_store.get_ram_usage_bytes()
    
    # Calculate Warm Store rows count
    import sqlite3
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("SELECT count(*) FROM parent_contexts")
    parents_count = c.fetchone()[0]
    conn.close()
    
    # Get cache status
    cache_entries = len(semantic_cache.exact_cache)
    
    return {
        "ram_stats": ram_stats,
        "database_stats": {
            "hot_vectors_count": ram_stats.get("num_vectors", 0),
            "warm_parents_count": parents_count,
            "semantic_cache_entries": cache_entries
        }
    }

@app.post("/api/ingest")
def post_ingest(req: IngestRequest):
    try:
        paragraphs = [p.strip() for p in req.content.split("\n") if p.strip()]
        if not paragraphs:
            raise HTTPException(status_code=400, detail="Document content cannot be empty.")
            
        ingest_document(
            tenant_id=req.tenant_id,
            doc_name=req.doc_name,
            paragraphs=paragraphs
        )
        return {"status": "success", "message": f"Successfully ingested {req.doc_name} into Dual Store."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/ingest-file")
async def post_ingest_file(
    file: UploadFile = File(...),
    tenant_id: str = Form("tenant_alpha")
):
    """
    Endpoint to ingest PDF or DOCX file.
    Extracts text/tables, chunks into parent/child format, and indexes vectors.
    """
    try:
        file_bytes = await file.read()
        paragraphs = document_parser.parse_file(file.filename, file_bytes)
        
        if not paragraphs:
            raise HTTPException(
                status_code=400, 
                detail=f"No readable paragraphs or tables could be extracted from '{file.filename}'."
            )
            
        ingest_document(
            tenant_id=tenant_id,
            doc_name=file.filename,
            paragraphs=paragraphs
        )
        
        return {
            "status": "success",
            "message": f"Successfully ingested '{file.filename}' into Decoupled Dual Store.",
            "paragraphs_ingested": len(paragraphs)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/reset")
def post_reset():
    try:
        reset_database()
        return {"status": "success", "message": "Database successfully reset to default architecture specification documents."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/cache/clear")
def post_clear_cache():
    try:
        semantic_cache.clear()
        return {"status": "success", "message": "Semantic cache successfully cleared."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
