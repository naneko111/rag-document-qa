"""
vector_store.py
Manages document embeddings and similarity search using ChromaDB.

Embedding model: all-MiniLM-L6-v2
- Fast, lightweight, runs locally — no API key needed.
- 384-dimensional embeddings, cosine similarity.
"""

import uuid
from typing import List, Dict, Any

import chromadb
from sentence_transformers import SentenceTransformer


class VectorStore:
    def __init__(
        self,
        collection_name: str = "documents",
        persist_directory: str = "./chroma_db",
    ):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        print("Loading embedding model...")
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        print("Embedding model ready.")

    def add_chunks(
        self,
        chunks: List[str],
        metadata: Dict[str, Any] = None,
    ) -> None:
        """
        Embed a list of text chunks and store them in ChromaDB.

        Args:
            chunks:   List of text strings to embed and store.
            metadata: Optional dict applied to all chunks (e.g. source filename).
        """
        if not chunks:
            return

        embeddings = self.embedder.encode(chunks, show_progress_bar=True).tolist()
        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [metadata or {} for _ in chunks]

        self.collection.add(
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
            ids=ids,
        )
        print(f"Stored {len(chunks)} chunks in vector store.")

    def query(self, query_text: str, n_results: int = 5) -> List[str]:
        """
        Retrieve the top-k most semantically similar chunks.

        Args:
            query_text: The user's question or search string.
            n_results:  Number of chunks to retrieve.

        Returns:
            List of relevant text chunks.
        """
        query_embedding = self.embedder.encode([query_text]).tolist()
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
        )
        return results["documents"][0]

    def count(self) -> int:
        """Return total number of stored chunks."""
        return self.collection.count()

    def clear(self) -> None:
        """Delete and recreate the collection (wipes all stored chunks)."""
        name = self.collection.name
        self.client.delete_collection(name)
        self.collection = self.client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )
        print("Vector store cleared.")
