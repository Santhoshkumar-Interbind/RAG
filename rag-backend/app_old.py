import os
import json
import faiss
import numpy as np
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

HF_API_TOKEN = os.getenv("HF_API_TOKEN")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEN_MODEL = "bigcode/starcoder"
EMBED_URL = "https://api-inference.huggingface.co/embeddings"
GEN_URL_BASE = "https://api-inference.huggingface.co/models/"

HEADERS = {"Authorization": f"Bearer {HF_API_TOKEN}"}
INDEX_DIR = "index_data"

app = FastAPI()
index = None
metadata = []

@app.on_event("startup")
def load_index():
    global index, metadata
    meta_path = os.path.join(INDEX_DIR, "meta.json")
    idx_path = os.path.join(INDEX_DIR, "faiss.index")
    if not os.path.exists(meta_path) or not os.path.exists(idx_path):
        raise RuntimeError("Index not found. Run the indexer first.")
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    index = faiss.read_index(idx_path)

def embed_text(text):
    payload = {"model": EMBEDDING_MODEL, "input": text}
    r = requests.post(EMBED_URL, headers=HEADERS, json=payload, timeout=60)
    r.raise_for_status()
    data = r.json()
    if isinstance(data, dict) and "embedding" in data:
        return np.array(data["embedding"], dtype="float32")
    if isinstance(data, list):
        return np.array(data[0]["embedding"], dtype="float32")
    raise RuntimeError("Unexpected embedding response")

class Query(BaseModel):
    query: str
    top_k: int = 5

@app.post("/retrieve")
def retrieve(q: Query):
    if index is None:
        raise HTTPException(status_code=500, detail="Index not loaded")
    qemb = embed_text(q.query).reshape(1, -1)
    D, I = index.search(qemb, q.top_k)
    results = []
    for idx, dist in zip(I[0], D[0]):
        meta = metadata[idx]
        results.append({"score": float(dist), "path": meta["path"], "text": meta["text"]})
    return {"results": results}

class GenerateRequest(BaseModel):
    instruction: str
    context_chunks: list
    max_new_tokens: int = 512

@app.post("/generate")
def generate(req: GenerateRequest):
    context = "\n\n---\n\n".join(req.context_chunks)
    prompt = f"### Context:\n{context}\n\n### Instruction:\n{req.instruction}\n\n### Result:\n"
    payload = {"inputs": prompt, "parameters": {"max_new_tokens": req.max_new_tokens, "temperature": 0.2}}
    r = requests.post(GEN_URL_BASE + GEN_MODEL, headers=HEADERS, json=payload, timeout=120)
    r.raise_for_status()
    return r.json()