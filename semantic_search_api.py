from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import faiss
import time
from sentence_transformers import SentenceTransformer, CrossEncoder

app = FastAPI()

# -------- Load Documents --------
documents = []
with open("docs.txt", "r", encoding="utf-8") as f:
    for idx, line in enumerate(f.readlines()):
        documents.append({
            "id": idx,
            "content": line.strip(),
            "metadata": {"source": f"doc_{idx}"}
        })

TOTAL_DOCS = len(documents)

# -------- Load Local Embedding Model --------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

doc_texts = [doc["content"] for doc in documents]
doc_embeddings = embed_model.encode(doc_texts, convert_to_numpy=True)

# Normalize for cosine similarity
faiss.normalize_L2(doc_embeddings)

dim = doc_embeddings.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(doc_embeddings)

# -------- Load Cross-Encoder for Reranking --------
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# -------- Request Model --------
class SearchRequest(BaseModel):
    query: str
    k: int = 5
    rerank: bool = True
    rerankK: int = 3

@app.get("/")
def root():
    return {"message": "Semantic Search API Running (Local Models)"}

@app.post("/search")
def search(req: SearchRequest):
    start_time = time.time()

    if not req.query.strip():
        return {
            "results": [],
            "reranked": False,
            "metrics": {
                "latency": 0,
                "totalDocs": TOTAL_DOCS
            }
        }

    # -------- Stage 1: Vector Search --------
    query_embedding = embed_model.encode([req.query], convert_to_numpy=True)
    faiss.normalize_L2(query_embedding)

    scores, indices = index.search(query_embedding, req.k)

    candidates = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        candidates.append({
            "id": documents[idx]["id"],
            "score": float(max(0, min(1, score))),
            "content": documents[idx]["content"],
            "metadata": documents[idx]["metadata"]
        })

    # -------- Stage 2: Re-ranking --------
    reranked = False
    if req.rerank and candidates:
        reranked = True
        pairs = [(req.query, c["content"]) for c in candidates]
        rerank_scores = reranker.predict(pairs)

        for i in range(len(candidates)):
            candidates[i]["score"] = float(
                max(0, min(1, rerank_scores[i] / 10))
            )

    candidates = sorted(candidates, key=lambda x: x["score"], reverse=True)
    final_results = candidates[:req.rerankK]

    latency = int((time.time() - start_time) * 1000)

    return {
        "results": final_results,
        "reranked": reranked,
        "metrics": {
            "latency": latency,
            "totalDocs": TOTAL_DOCS
        }
    }
