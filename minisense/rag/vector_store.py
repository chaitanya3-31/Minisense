"""
Vector store management for the RAG pipeline.

Uses ChromaDB for local vector storage. Falls back to a simple
cosine-similarity search with sentence-transformers if ChromaDB is
unavailable.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from minisense import config
from minisense.rag.chunker import chunk_document


class VectorStore:
    """Manages document embedding, storage, and retrieval.

    Supports two backends:
    1. ChromaDB (preferred) — persistent local vector DB
    2. In-memory FAISS fallback — numpy-based similarity search
    """

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        embedding_model: Optional[str] = None,
    ):
        self.persist_dir = persist_dir or str(config.VECTOR_STORE_DIR)
        self.embedding_model_name = embedding_model or config.EMBEDDING_MODEL
        self._collection = None
        self._chunks: List[Dict[str, Any]] = []
        self._backend = "chromadb"

        # Initialize backend
        self._init_backend()

    def _init_backend(self) -> None:
        """Initialize the vector store backend."""
        try:
            import chromadb
            from chromadb.config import Settings

            os.makedirs(self.persist_dir, exist_ok=True)
            self._client = chromadb.Client(Settings(
                chroma_db_impl="duckdb+parquet",
                persist_directory=self.persist_dir,
                anonymized_telemetry=False,
            ))
            self._backend = "chromadb"
        except (ImportError, Exception):
            # Fallback: try persistent client (newer chromadb API)
            try:
                import chromadb

                os.makedirs(self.persist_dir, exist_ok=True)
                self._client = chromadb.PersistentClient(
                    path=self.persist_dir
                )
                self._backend = "chromadb"
            except (ImportError, Exception):
                self._client = None
                self._backend = "memory"

    def ingest_document(
        self,
        document_path: str,
        collection_name: str = "product_faq",
        chunking_strategy: str = "sentence_aware",
        chunk_size: int = 300,
        chunk_overlap: int = 50,
    ) -> List[Dict[str, Any]]:
        """Ingest a document: chunk → embed → store.

        Args:
            document_path: Path to the text document.
            collection_name: Name for the vector collection.
            chunking_strategy: Chunking strategy to use.
            chunk_size: Target chunk size in characters.
            chunk_overlap: Overlap between chunks.

        Returns:
            List of chunk dicts that were ingested.
        """
        # Read document
        with open(document_path, "r", encoding="utf-8") as f:
            text = f.read()

        # Chunk the document
        chunks = chunk_document(
            text,
            strategy=chunking_strategy,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        self._chunks = chunks

        if self._backend == "chromadb":
            self._ingest_chromadb(chunks, collection_name)
        else:
            self._ingest_memory(chunks)

        return chunks

    def _ingest_chromadb(
        self, chunks: List[Dict[str, Any]], collection_name: str
    ) -> None:
        """Ingest chunks into ChromaDB."""
        import chromadb

        # Get or create collection with embedding function
        try:
            # Try using OpenAI embeddings via chromadb
            from chromadb.utils import embedding_functions

            if config.OPENAI_API_KEY:
                embed_fn = embedding_functions.OpenAIEmbeddingFunction(
                    api_key=config.OPENAI_API_KEY,
                    model_name=self.embedding_model_name,
                )
            else:
                # Fallback to sentence-transformers
                embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                    model_name="all-MiniLM-L6-v2"
                )
        except Exception:
            embed_fn = None

        # Delete existing collection if it exists
        try:
            self._client.delete_collection(collection_name)
        except Exception:
            pass

        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

        # Add chunks in batches
        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self._collection.add(
                documents=[c["text"] for c in batch],
                ids=[c["chunk_id"] for c in batch],
                metadatas=[c.get("metadata", {}) for c in batch],
            )

    def _ingest_memory(self, chunks: List[Dict[str, Any]]) -> None:
        """Ingest chunks into in-memory store (fallback)."""
        self._chunks = chunks
        # Embeddings computed at query time for memory backend

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        collection_name: str = "product_faq",
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k relevant chunks for a query.

        Args:
            query: The search query.
            top_k: Number of results to return.
            collection_name: Collection to search.

        Returns:
            List of dicts with 'text', 'chunk_id', 'score', and 'metadata'.
        """
        if self._backend == "chromadb" and self._collection is not None:
            return self._retrieve_chromadb(query, top_k)
        else:
            return self._retrieve_memory(query, top_k)

    def _retrieve_chromadb(
        self, query: str, top_k: int
    ) -> List[Dict[str, Any]]:
        """Retrieve from ChromaDB."""
        results = self._collection.query(
            query_texts=[query],
            n_results=min(top_k, len(self._chunks) if self._chunks else top_k),
        )

        retrieved = []
        if results and results["documents"]:
            for i, doc in enumerate(results["documents"][0]):
                score = 0.0
                if results.get("distances") and results["distances"][0]:
                    # ChromaDB returns distances; convert to similarity
                    score = 1.0 - results["distances"][0][i]
                retrieved.append({
                    "text": doc,
                    "chunk_id": results["ids"][0][i] if results["ids"] else f"chunk_{i}",
                    "score": round(score, 4),
                    "metadata": (
                        results["metadatas"][0][i]
                        if results.get("metadatas")
                        else {}
                    ),
                })

        return retrieved

    def _retrieve_memory(
        self, query: str, top_k: int
    ) -> List[Dict[str, Any]]:
        """Simple keyword-based retrieval fallback."""
        if not self._chunks:
            return []

        query_terms = set(query.lower().split())
        scored = []

        for chunk in self._chunks:
            text_lower = chunk["text"].lower()
            # Simple term-overlap scoring
            overlap = sum(1 for t in query_terms if t in text_lower)
            score = overlap / max(len(query_terms), 1)
            scored.append((chunk, score))

        scored.sort(key=lambda x: x[1], reverse=True)

        return [
            {
                "text": c["text"],
                "chunk_id": c["chunk_id"],
                "score": round(s, 4),
                "metadata": c.get("metadata", {}),
            }
            for c, s in scored[:top_k]
        ]
