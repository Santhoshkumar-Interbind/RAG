import os
import json
import requests
import faiss
from tqdm import tqdm
import argparse
import numpy as np
from typing import List, Dict, Any, Generator, Tuple
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
# Configuration
# HF_API_TOKEN = os.getenv("HF_API_TOKEN")  # set this before running
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 600  # Reduced from 1200
CHUNK_OVERLAP = 100  # Reduced from 200
BATCH_SIZE = 5  # Number of files to process in a batch

# Disable parallel tokenization to avoid memory issues
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# API configuration
# HEADERS = {"Authorization": f"Bearer {HF_API_TOKEN}"} if HF_API_TOKEN else {}
# EMBED_URL = "https://api-inference.huggingface.co/embeddings"

def list_source_files(root):
    exts = {".java", ".kt", ".xml", ".properties", ".md", ".txt"}
    ignore_dirs = {"target", ".git", "node_modules"}
    for dirpath, dirnames, filenames in os.walk(root):
        if any(part in ignore_dirs for part in dirpath.split(os.sep)):
            continue
        for f in filenames:
            if os.path.splitext(f)[1] in exts:
                yield os.path.join(dirpath, f)

def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    start = 0
    L = len(text)
    while start < L:
        end = min(L, start + size)
        yield text[start:end]
        if end == L:
            break
        start = max(0, end - overlap)

def get_embedding(text):
    """Get embedding using a local model instead of the API."""
    try:
        # The model returns a numpy array, convert to list for JSON serialization
        return model.encode(text).tolist()
    except Exception as e:
        print(f"Error generating embedding: {e}")
        # Return a zero vector of appropriate dimension (384 for all-MiniLM-L6-v2)
        return [0.0] * 384

def process_files_in_batches(files: List[str], project_root: str) -> Generator[Tuple[str, str], None, None]:
    """Process files in smaller batches to reduce memory usage."""
    for filepath in files:
        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as fh:
                text = fh.read()
            yield filepath, text
        except Exception as e:
            print(f"Error reading {filepath}: {e}")
            continue

def build_index(project_root: str, out_dir: str = "index_data", workers: int = 1) -> None:
    """Build the search index from source files.
    
    Args:
        project_root: Root directory of the project to index
        out_dir: Directory to save the index files
        workers: Number of worker processes (currently not used, kept for future implementation)
    """
    print(f"Starting index build with {workers} worker(s)")
    os.makedirs(out_dir, exist_ok=True)
    metadata = []
    vectors = []
    
    # Get all files first to show progress
    files = list(list_source_files(project_root))
    print(f"Found {len(files)} files to process")
    
    # Process files in batches
    for filepath, text in tqdm(
        process_files_in_batches(files, project_root),
        total=len(files),
        desc="Processing files"
    ):
        try:
            # Process text in chunks
            for chunk in chunk_text(text):
                try:
                    emb = get_embedding(chunk)
                    metadata.append({
                        "path": os.path.relpath(filepath, project_root),
                        "text": chunk
                    })
                    vectors.append(emb)
                except Exception as e:
                    print(f"Error processing chunk in {filepath}: {e}")
                    continue
                    
        except Exception as e:
            print(f"Error processing {filepath}: {e}")
            continue
            
    print(f"Processed {len(metadata)} chunks from {len(files)} files")

    import numpy as np
    vecs = np.array(vectors).astype("float32")
    dim = vecs.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(vecs)
    faiss.write_index(index, os.path.join(out_dir, "faiss.index"))
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print("Index built:", out_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build a search index for code retrieval")
    parser.add_argument(
        "project_root",
        help="Path to the project root directory to index"
    )
    parser.add_argument(
        "--out", 
        default="index_data",
        help="Output directory for index files (default: index_data)"
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes (default: 1)"
    )
    
    args = parser.parse_args()
    
    try:
        build_index(
            project_root=args.project_root,
            out_dir=args.out,
            workers=args.workers
        )
        print("Indexing completed successfully!")
    except Exception as e:
        print(f"Error during indexing: {e}")
        raise