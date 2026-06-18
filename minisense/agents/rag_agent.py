"""
RAGAgent — Retrieves relevant FAQ chunks to add business context.

Responsibilities:
- Retrieve relevant chunks from the product FAQ document
- Add business context to the final answer
- Returns structured RetrievalResult (not free-form text)
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from minisense import config
from minisense.models.schemas import RetrievalResult, TaskSpec
from minisense.rag.pipeline import RAGPipeline


class RAGAgent:
    """Agent that retrieves business context from the product FAQ.

    Uses the RAG pipeline to find relevant document chunks and returns
    a structured RetrievalResult.
    """

    AGENT_NAME = "RAGAgent"

    def __init__(self, rag_pipeline: Optional[RAGPipeline] = None):
        """Initialize RAGAgent with a RAG pipeline.

        Args:
            rag_pipeline: Pre-initialized RAG pipeline. If None, creates one.
        """
        self._pipeline = rag_pipeline or RAGPipeline()

    def execute(self, task: TaskSpec) -> RetrievalResult:
        """Execute a retrieval task.

        Args:
            task: Structured task specification with 'query' in parameters.

        Returns:
            RetrievalResult with retrieved chunks and formatted context.
        """
        params = task.parameters
        query = params.get("query", task.description)
        top_k = params.get("top_k", config.TOP_K)
        survey_metrics = params.get("survey_metrics")

        try:
            # Perform integrated retrieval (FAQ chunks + optional metrics)
            result = self._pipeline.integrate(
                query=query,
                survey_metrics=survey_metrics,
                top_k=top_k,
            )

            return RetrievalResult(
                task_id=task.task_id,
                agent=self.AGENT_NAME,
                query=query,
                retrieved_chunks=result["retrieved_chunks"],
                context_text=result["full_context"],
                num_chunks_retrieved=result["num_chunks"],
                success=True,
            )

        except Exception as e:
            return RetrievalResult(
                task_id=task.task_id,
                agent=self.AGENT_NAME,
                query=query,
                success=False,
                error=str(e),
            )

    @property
    def pipeline(self) -> RAGPipeline:
        """Access the underlying RAG pipeline."""
        return self._pipeline
