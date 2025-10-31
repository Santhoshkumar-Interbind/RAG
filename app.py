import os
import json
import faiss
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# Load environment variables from .env file
load_dotenv()

# Initialize the sentence transformer model
EMBEDDING_MODEL = "all-mpnet-base-v2"
model = SentenceTransformer(EMBEDDING_MODEL)

GEN_MODEL = "bigcode/starcoder"  # or a model you prefer
GEN_URL_BASE = "https://api-inference.huggingface.co/models/"
HF_API_TOKEN = os.getenv("HF_API_TOKEN")
HEADERS = {"Authorization": f"Bearer {HF_API_TOKEN}"} if HF_API_TOKEN else {}

INDEX_DIR = "index_data"

app = FastAPI()

# Load index and metadata at startup
index = None
metadata = []

@app.on_event("startup")
def load_index():
    global index, metadata
    meta_path = os.path.join(INDEX_DIR, "meta.json")
    idx_path = os.path.join(INDEX_DIR, "faiss.index")
    if not os.path.exists(meta_path) or not os.path.exists(idx_path):
        raise RuntimeError("Index not found. Run indexer first.")

    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    index = faiss.read_index(idx_path)

def embed_text(text):
    return model.encode(text, convert_to_numpy=True).tolist()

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
    context_chunks: list  # list of strings
    max_new_tokens: int = 512

@app.post("/generate")
def generate(req: GenerateRequest):
    # build prompt
    context = "\n\n---\n\n".join(req.context_chunks)
    prompt = f"### Context:\n{context}\n\n### Instruction:\n{req.instruction}\n\n### Result:\n"
    payload = {"inputs": prompt, "parameters": {"max_new_tokens": req.max_new_tokens, "temperature": 0.2}}
    r = requests.post(GEN_URL_BASE + GEN_MODEL, headers=HEADERS, json=payload, timeout=120)
    r.raise_for_status()
    return r.json()


# from flask import Flask, request, jsonify
# from sentence_transformers import SentenceTransformer
# import faiss
# import json
# import os
#
# app = Flask(__name__)
#
# # Load the local model
# print("Loading model...")
# model = SentenceTransformer('all-MiniLM-L6-v2')
#
# # Load the FAISS index and metadata
# print("Loading index...")
# index_dir = "index_data"
# index = faiss.read_index(os.path.join(index_dir, "faiss.index"))
# with open(os.path.join(index_dir, "meta.json"), "r") as f:
#     metadata = json.load(f)
#
# @app.route("/query", methods=["POST"])
# def query():
#     try:
#         data = request.json
#         query_text = data.get("query", "")
#         top_k = min(int(data.get("top_k", 3)), 10)
#
#         print(f"Processing query: {query_text}")
#         query_embedding = model.encode([query_text])
#         distances, indices = index.search(query_embedding, k=top_k)
#
#         results = []
#         for i, idx in enumerate(indices[0]):
#             if idx < len(metadata):
#                 results.append({
#                     "score": float(distances[0][i]),
#                     "path": metadata[idx]["path"],
#                     "text": metadata[idx]["text"][:200] + "..."
#                 })
#
#         return jsonify({"results": results})
#
#     except Exception as e:
#         print(f"Error: {str(e)}")
#         return jsonify({"error": str(e)}), 500
#
# if __name__ == "__main__":
#     print("Starting server...")
#     app.run(host="0.0.0.0", port=5000, debug=True)