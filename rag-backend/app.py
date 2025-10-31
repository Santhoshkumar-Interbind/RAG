from flask import Flask, request, jsonify
from flask_cors import CORS
from sentence_transformers import SentenceTransformer
import faiss
import json
import os

app = Flask(__name__)
CORS(app)
# Configuration
MODEL_NAME = 'all-MiniLM-L6-v2'
INDEX_DIR = os.path.join(os.path.dirname(__file__), 'index_data')

# Initialize model and index
print("Loading model...")
model = SentenceTransformer(MODEL_NAME)

print("Loading index...")
index_path = os.path.join(INDEX_DIR, 'faiss.index')
meta_path = os.path.join(INDEX_DIR, 'meta.json')

if not os.path.exists(index_path) or not os.path.exists(meta_path):
    raise FileNotFoundError("Index files not found. Please run indexer.py first.")

index = faiss.read_index(index_path)
with open(meta_path, 'r') as f:
    metadata = json.load(f)

@app.route('/')
def home():
    return "RAG API is running. Use POST /query to search."

@app.route('/query', methods=['POST'])
def query():
    try:
        data = request.get_json()
        if not data or 'query' not in data:
            return jsonify({"error": "Missing 'query' in request"}), 400

        query_text = data['query']
        top_k = min(int(data.get('top_k', 3)), 10)

        print(f"Processing query: {query_text}")
        query_embedding = model.encode([query_text])
        distances, indices = index.search(query_embedding, k=top_k)

        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(metadata):
                results.append({
                    'score': float(distances[0][i]),
                    'path': metadata[idx]['path'],
                    'text': metadata[idx]['text'][:200] + ('...' if len(metadata[idx]['text']) > 200 else '')
                })

        return jsonify({"results": results})

    except Exception as e:
        print(f"Error: {str(e)}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    port = 5001
    print(f"Starting RAG server on http://localhost:{port}")
    try:
        app.run(host='0.0.0.0', port=port, debug=True)
    except OSError as e:
        if "Address already in use" in str(e):
            print(f"\nError: Port {port} is in use. Please close the program using this port or use a different port.")
            print("You can find the process using the port with: lsof -i :5001")
        raise