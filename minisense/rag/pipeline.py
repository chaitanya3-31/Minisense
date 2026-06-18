"""
Complete RAG pipeline: Ingest → Retrieve → Integrate.

This module ties together the chunker, vector store, and prompt integration
to provide a single interface for the RAGAgent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from minisense import config
from minisense.rag.chunker import chunk_document
from minisense.rag.vector_store import VectorStore


class RAGPipeline:
    """End-to-end RAG pipeline for product FAQ retrieval.

    Workflow:
    1. **Ingest**: Chunk the FAQ document using sentence-aware strategy,
       embed chunks, and store in local vector store.
    2. **Retrieve**: Given a query, find top-k relevant chunks.
    3. **Integrate**: Format retrieved context for injection into LLM prompts
       alongside structured survey metrics.
    """

    def __init__(
        self,
        document_path: Optional[str] = None,
        vector_store: Optional[VectorStore] = None,
    ):
        self.document_path = document_path or str(config.FAQ_DOCUMENT_PATH)
        self.vector_store = vector_store or VectorStore()
        self._ingested = False
        self._chunks: List[Dict[str, Any]] = []

    def ingest(
        self,
        chunking_strategy: Optional[str] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Ingest the FAQ document into the vector store.

        Args:
            chunking_strategy: Override default chunking strategy.
            chunk_size: Override default chunk size.
            chunk_overlap: Override default chunk overlap.

        Returns:
            List of ingested chunks.
        """
        strategy = chunking_strategy or config.CHUNKING_STRATEGY
        size = chunk_size or config.CHUNK_SIZE
        overlap = chunk_overlap or config.CHUNK_OVERLAP

        self._chunks = self.vector_store.ingest_document(
            document_path=self.document_path,
            collection_name="product_faq",
            chunking_strategy=strategy,
            chunk_size=size,
            chunk_overlap=overlap,
        )
        self._ingested = True
        return self._chunks

    def retrieve(
        self, query: str, top_k: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant chunks for a query.

        Args:
            query: The search query.
            top_k: Number of results to return.

        Returns:
            List of relevant chunk dicts.
        """
        if not self._ingested:
            self.ingest()

        k = top_k or config.TOP_K
        return self.vector_store.retrieve(query, top_k=k)

    def integrate(
        self,
        query: str,
        survey_metrics: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Retrieve context and format for prompt injection.

        This combines retrieved FAQ chunks with structured survey data
        to create a rich context for the LLM's final answer generation.

        Args:
            query: The user's question.
            survey_metrics: Structured data from DataAgent.
            top_k: Number of chunks to retrieve.

        Returns:
            Dict with formatted context, chunks, and metadata.
        """
        chunks = self.retrieve(query, top_k)

        # Format retrieved context
        context_parts = []
        for i, chunk in enumerate(chunks):
            context_parts.append(
                f"[Source {i + 1}] (relevance: {chunk.get('score', 'N/A')})\n"
                f"{chunk['text']}"
            )
        retrieved_context = "\n\n---\n\n".join(context_parts)

        # Format survey metrics if provided
        metrics_context = ""
        if survey_metrics:
            metrics_context = _format_metrics_for_prompt(survey_metrics)

        # Combined prompt context
        full_context = ""
        if retrieved_context:
            full_context += (
                "## Business Context (from Product FAQ)\n\n"
                f"{retrieved_context}\n\n"
            )
        if metrics_context:
            full_context += (
                "## Survey Data Metrics\n\n"
                f"{metrics_context}\n\n"
            )

        return {
            "query": query,
            "retrieved_chunks": chunks,
            "num_chunks": len(chunks),
            "retrieved_context": retrieved_context,
            "metrics_context": metrics_context,
            "full_context": full_context,
        }

    @property
    def chunks(self) -> List[Dict[str, Any]]:
        """Access the ingested chunks."""
        return self._chunks


def _format_metrics_for_prompt(metrics: Dict[str, Any]) -> str:
    """Format structured survey metrics into readable text for LLM prompt.

    Args:
        metrics: Dict of computed survey metrics.

    Returns:
        Formatted string for prompt injection.
    """
    parts = []

    if "average_csat" in metrics:
        parts.append(f"- Average CSAT Score: {metrics['average_csat']:.2f}")
    if "average_rating" in metrics:
        parts.append(f"- Average Rating: {metrics['average_rating']:.2f}")
    if "total_responses" in metrics:
        parts.append(f"- Total Responses Analyzed: {metrics['total_responses']:,}")
    if "csat_distribution" in metrics:
        dist = metrics["csat_distribution"]
        dist_str = ", ".join(f"{k}★: {v}" for k, v in dist.items())
        parts.append(f"- CSAT Distribution: {dist_str}")
    if "promoters_pct" in metrics:
        parts.append(f"- Promoters (4-5★): {metrics['promoters_pct']:.1f}%")
    if "detractors_pct" in metrics:
        parts.append(f"- Detractors (1-2★): {metrics['detractors_pct']:.1f}%")
    if "top_complaints" in metrics:
        complaints = metrics["top_complaints"]
        for c in complaints[:5]:
            parts.append(
                f"- Top Complaint: {c['theme']} ({c['count']} mentions)"
            )
    if "top_praises" in metrics:
        praises = metrics["top_praises"]
        for p in praises[:5]:
            parts.append(
                f"- Top Praise: {p['theme']} ({p['count']} mentions)"
            )

    return "\n".join(parts) if parts else "No metrics available."
