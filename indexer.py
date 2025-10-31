import os
import json
import faiss
import numpy as np
from tqdm import tqdm
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# Load environment variables from .env file
load_dotenv()

# Initialize the sentence transformer model
EMBEDDING_MODEL = "all-mpnet-base-v2"
model = SentenceTransformer(EMBEDDING_MODEL)

CHUNK_SIZE = 1200   # chars
CHUNK_OVERLAP = 200

# Create index directory if it doesn't exist
INDEX_DIR = "index_data"
os.makedirs(INDEX_DIR, exist_ok=True)

def list_source_files(root):
    exts = {".java", ".kt", ".xml", ".properties", ".md", ".txt"}
    ignore_dirs = {"target", ".git", "node_modules"}
    for dirpath, dirnames, filenames in os.walk(root):
        # skip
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
    # Use the local sentence transformer model to get embeddings
    return model.encode(text, convert_to_numpy=True).tolist()

def build_index(project_root, out_dir="index_data"):
    print(f"Starting to index files in: {project_root}")
    os.makedirs(out_dir, exist_ok=True)
    metadata = []
    vectors = []
    processed_files = 0
    skipped_files = 0
    total_chunks = 0
    
    # Get the list of files first to show progress
    files = list(list_source_files(project_root))
    print(f"Found {len(files)} files to process")
    
    for filepath in tqdm(files, desc="Processing files"):
        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as fh:
                text = fh.read()
            
            chunks = list(chunk_text(text))
            if not chunks:
                skipped_files += 1
                continue
                
            for chunk in chunks:
                try:
                    emb = get_embedding(chunk)
                    metadata.append({
                        "path": os.path.relpath(filepath, project_root),
                        "text": chunk
                    })
                    vectors.append(emb)
                    total_chunks += 1
                except Exception as e:
                    print(f"Error processing chunk in {filepath}: {str(e)}")
                    continue
                    
            processed_files += 1
            if processed_files % 10 == 0:
                print(f"Processed {processed_files}/{len(files)} files, {total_chunks} chunks so far...")
                
        except Exception as e:
            print(f"Error processing {filepath}: {str(e)}")
            skipped_files += 1
            continue
            
    print(f"\nProcessing complete. Processed {processed_files} files, skipped {skipped_files} files, created {total_chunks} chunks.")

    if not vectors:
        print("No vectors were generated. Cannot create index.")
        return
        
    try:
        print(f"Creating FAISS index with {len(vectors)} vectors...")
        vecs = np.array(vectors).astype("float32")
        dim = vecs.shape[1]
        print(f"Vector dimension: {dim}")
        
        index = faiss.IndexFlatL2(dim)
        print("Adding vectors to index...")
        index.add(vecs)
        
        print("Saving index and metadata...")
        index_path = os.path.join(out_dir, "faiss.index")
        meta_path = os.path.join(out_dir, "meta.json")
        
        faiss.write_index(index, index_path)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
            
        print(f"\nIndex built successfully!")
        print(f"- Index file: {index_path}")
        print(f"- Metadata file: {meta_path}")
        print(f"- Total files processed: {processed_files}")
        print(f"- Total chunks indexed: {len(vectors)}")
        
    except Exception as e:
        print(f"Error creating index: {str(e)}")
        raise

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("project_root", help="Path to your Maven project")
    parser.add_argument("--out", default="index_data")
    args = parser.parse_args()
    build_index(args.project_root, args.out)