# RAG prototype inside existing Maven repo

This repository shows how to add a Retrieval-Augmented Generation pipeline that indexes your Maven project and provides an IntelliJ plugin that calls it.

Quickstart:
1. Backend:
   - cd rag-backend
   - export HF_API_TOKEN=<your-token>
   - python -m venv .venv && source .venv/bin/activate
   - pip install -r requirements.txt
   - python indexer.py ../    # run against your Maven project root (adjust path)
   - uvicorn app:app --reload --port 8000

2. Plugin:
   - cd intellij-plugin
   - ./gradlew runIde
   - In the sandboxed IDE: open a file from your Maven project, right click -> RAG Generate

Notes:
- For production use self-hosted embeddings + TGI or use HF private endpoints.
- Improve chunking (AST-based), store offsets for granular patches, and run network calls off the UI thread.