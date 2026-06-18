"""
Pydantic data models and typed schemas for MiniSense.

All sub-agents communicate via structured typed outputs — never free-form text.
The Orchestrator passes structured TaskSpec objects to sub-agents, and each
sub-agent returns a typed result dataclass/model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Survey response schema (mirrors Appendix A)
# ---------------------------------------------------------------------------

class SurveyResponse(BaseModel):
    """Single survey response record."""
    response_id: str
    date: str  # ISO format YYYY-MM-DD
    business_id: str
    business_name: str
    survey_id: str
    survey_name: str
    rating: int = Field(ge=1, le=5, description="Rating 1-5, 1=worst 5=best")
    csat_score: int = Field(ge=1, le=5, description="CSAT score 1-5")
    response_channel: str
    free_text: str


# ---------------------------------------------------------------------------
# Task specification — structured contract between Orchestrator and Sub-Agents
# ---------------------------------------------------------------------------

class TaskType(str, Enum):
    """Types of tasks the orchestrator can dispatch."""
    COMPUTE_METRICS = "compute_metrics"
    RETRIEVE_CONTEXT = "retrieve_context"
    COMPARE_PERIODS = "compare_periods"
    GENERATE_SUMMARY = "generate_summary"


class TaskSpec(BaseModel):
    """
    Structured task specification passed from Orchestrator to Sub-Agents.
    This is NOT raw text — it is a typed contract.
    """
    task_id: str
    task_type: TaskType
    description: str
    parameters: Dict[str, Any] = Field(default_factory=dict)
    depends_on: List[str] = Field(
        default_factory=list,
        description="Task IDs this task depends on"
    )


# ---------------------------------------------------------------------------
# Sub-Agent structured outputs
# ---------------------------------------------------------------------------

class MetricResult(BaseModel):
    """Structured output from DataAgent."""
    task_id: str
    agent: str = "DataAgent"
    metrics: Dict[str, Any] = Field(default_factory=dict)
    top_themes: List[Dict[str, Any]] = Field(default_factory=list)
    total_responses: int = 0
    average_rating: float = 0.0
    average_csat: float = 0.0
    rating_distribution: Dict[str, int] = Field(default_factory=dict)
    date_range: Dict[str, str] = Field(default_factory=dict)
    success: bool = True
    error: Optional[str] = None


class RetrievalResult(BaseModel):
    """Structured output from RAGAgent."""
    task_id: str
    agent: str = "RAGAgent"
    query: str
    retrieved_chunks: List[Dict[str, Any]] = Field(default_factory=list)
    context_text: str = ""
    num_chunks_retrieved: int = 0
    success: bool = True
    error: Optional[str] = None


class ComparisonResult(BaseModel):
    """Structured output from ComparisonAgent."""
    task_id: str
    agent: str = "ComparisonAgent"
    period_1: Dict[str, Any] = Field(default_factory=dict)
    period_2: Dict[str, Any] = Field(default_factory=dict)
    changes: List[Dict[str, Any]] = Field(default_factory=list)
    significant_shifts: List[str] = Field(default_factory=list)
    summary_stats: Dict[str, Any] = Field(default_factory=dict)
    success: bool = True
    error: Optional[str] = None


class SummaryResult(BaseModel):
    """Structured output from SummaryAgent."""
    task_id: str
    agent: str = "SummaryAgent"
    narrative: str = ""
    key_insights: List[str] = Field(default_factory=list)
    confidence: float = 0.0
    success: bool = True
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Orchestrator plan and final response
# ---------------------------------------------------------------------------

class ExecutionPlan(BaseModel):
    """The orchestrator's plan — a DAG of TaskSpecs."""
    question: str
    tasks: List[TaskSpec]
    execution_order: List[str] = Field(
        default_factory=list,
        description="Ordered list of task_ids for execution"
    )


class FinalResponse(BaseModel):
    """Final response returned to the user."""
    question: str
    answer: str  # Coherent narrative paragraph
    supporting_data: Dict[str, Any] = Field(default_factory=dict)
    sources: List[str] = Field(default_factory=list)
    agent_results: Dict[str, Any] = Field(default_factory=dict)
    execution_plan: Optional[ExecutionPlan] = None


# ---------------------------------------------------------------------------
# API request/response models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    """API request model."""
    question: str = Field(
        ...,
        description="Natural language business question about survey data",
        min_length=5
    )


class QueryResponse(BaseModel):
    """API response model."""
    question: str
    answer: str
    supporting_data: Dict[str, Any] = Field(default_factory=dict)
    sources: List[str] = Field(default_factory=list)
