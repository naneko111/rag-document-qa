"""
rag.py
Core RAG pipeline: ingestion → retrieval → generation.

Flow:
  1. ingest()  — loads a document, chunks it, embeds it, stores it.
  2. query()   — embeds the question, retrieves top-k chunks, asks Claude.
"""

import os
from typing import List

import anthropic

from document_loader import load_document
from chunker import chunk_text
from vector_store import VectorStore


SYSTEM_PROMPT = """You are a helpful assistant that answers questions \
strictly based on the document context provided.

Rules:
- Only use information from the provided context.
- If the context does not contain enough information, say so clearly.
- Be concise and precise.
- Do not hallucinate or add information not present in the context.
"""


class RAGPipeline:
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        n_results: int = 5,
        model: str = "claude-sonnet-4-6",
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.n_results = n_results
        self.model = model

        self.vector_store = VectorStore()
        self.client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    def ingest(self, file_path: str) -> int:
        """
        Load a document, chunk it, and store embeddings.

        Returns:
            Number of chunks stored.
        """
        print(f"\n--- Ingesting: {file_path} ---")

        text = load_document(file_path)
        if not text.strip():
            raise ValueError("Document appears to be empty or unreadable.")

        chunks = chunk_text(text, self.chunk_size, self.chunk_overlap)
        print(f"Created {len(chunks)} chunks.")

        source = os.path.basename(file_path)
        self.vector_store.add_chunks(chunks, metadata={"source": source})

        return len(chunks)

    def query(self, question: str) -> dict:
        """
        Retrieve relevant context and generate a grounded answer.

        Returns:
            Dict with 'answer' and 'sources' (retrieved chunks).
        """
        # Step 1: retrieve
        context_chunks = self.vector_store.query(question, n_results=self.n_results)

        if not context_chunks:
            return {
                "answer": "No documents have been ingested yet. Please upload a document first.",
                "sources": [],
            }

        context = "\n\n---\n\n".join(context_chunks)

        # Step 2: build prompt
        user_message = f"""Context:\n{context}\n\nQuestion: {question}"""

        # Step 3: generate
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )

        return {
            "answer": response.content[0].text,
            "sources": context_chunks,
        }

    def clear(self) -> None:
        """Remove all stored documents."""
        self.vector_store.clear()
