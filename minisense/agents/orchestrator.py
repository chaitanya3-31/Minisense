"""
Orchestrator Agent (Planner) — The top-level agent that:

1. Receives a natural language business question.
2. Breaks it into sub-tasks and routes each to the appropriate sub-agent.
3. Synthesizes sub-agent results into a final business-language answer.

The Orchestrator passes **structured TaskSpec** objects to sub-agents
(not just raw text), and sub-agents return **structured output**
(JSON / typed dataclass), not free-form text.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Dict, List, Optional

from minisense import config
from minisense.agents.comparison_agent import ComparisonAgent
from minisense.agents.data_agent import DataAgent
from minisense.agents.rag_agent import RAGAgent
from minisense.agents.summary_agent import SummaryAgent
from minisense.models.schemas import (
    ExecutionPlan,
    FinalResponse,
    TaskSpec,
    TaskType,
)
from minisense.rag.pipeline import RAGPipeline


class OrchestratorAgent:
    """Two-level orchestrator that plans, dispatches, and synthesizes.

    Architecture:
        User Question
             │
        ┌────▼────┐
        │Orchestr.│  ← Plans sub-tasks, routes to agents
        └────┬────┘
             │
     ┌───────┼───────┬──────────┐
     ▼       ▼       ▼          ▼
   Data    RAG    Comparison  Summary
   Agent   Agent    Agent      Agent
     │       │       │          │
     └───────┴───────┴──────────┘
             │
        Final Narrative Answer
    """

    def __init__(
        self,
        survey_data_path: Optional[str] = None,
        faq_document_path: Optional[str] = None,
        rag_pipeline: Optional[RAGPipeline] = None,
    ):
        """Initialize orchestrator and all sub-agents.

        Args:
            survey_data_path: Path to survey_responses.json.
            faq_document_path: Path to product_faq.txt.
            rag_pipeline: Pre-initialized RAG pipeline.
        """
        # Initialize RAG pipeline
        self._rag_pipeline = rag_pipeline or RAGPipeline(
            document_path=faq_document_path or str(config.FAQ_DOCUMENT_PATH)
        )

        # Initialize sub-agents
        self._data_agent = DataAgent(survey_data_path=survey_data_path)
        self._rag_agent = RAGAgent(rag_pipeline=self._rag_pipeline)
        self._comparison_agent = ComparisonAgent(survey_data_path=survey_data_path)
        self._summary_agent = SummaryAgent()

        # LLM client for planning
        self._client = None
        self._model = config.LLM_MODEL

    def _get_client(self):
        """Lazy-initialize OpenAI client."""
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=config.OPENAI_API_KEY)
        return self._client

    async def answer(self, question: str) -> FinalResponse:
        """Process a business question end-to-end.

        1. Plan: Decompose question into sub-tasks.
        2. Execute: Dispatch each task to the appropriate agent.
        3. Synthesize: Combine results into a narrative answer.

        Args:
            question: Natural language business question.

        Returns:
            FinalResponse with narrative answer and supporting data.
        """
        # Step 1: Plan — decompose into sub-tasks
        plan = self._plan(question)

        # Step 2: Execute — dispatch to sub-agents in order
        results = self._execute_plan(plan)

        # Step 3: Synthesize — generate final narrative
        final = self._synthesize(question, plan, results)

        return final

    def answer_sync(self, question: str) -> FinalResponse:
        """Synchronous version of answer() for non-async contexts."""
        plan = self._plan(question)
        results = self._execute_plan(plan)
        return self._synthesize(question, plan, results)

    def _plan(self, question: str) -> ExecutionPlan:
        """Decompose a question into structured sub-tasks.

        Uses LLM to analyze the question and determine which agents
        are needed. Falls back to a heuristic planner if LLM is unavailable.

        Args:
            question: The user's natural language question.

        Returns:
            ExecutionPlan with ordered TaskSpecs.
        """
        try:
            return self._llm_plan(question)
        except Exception:
            return self._heuristic_plan(question)

    def _llm_plan(self, question: str) -> ExecutionPlan:
        """Use LLM to create an execution plan."""
        client = self._get_client()

        system_prompt = """You are a planning agent for a survey analysis system. 
Given a business question, decompose it into sub-tasks for these agents:
- DataAgent: Computes metrics (CSAT, ratings, themes, counts) from survey data
- RAGAgent: Retrieves business context from product FAQ
- ComparisonAgent: Compares two time periods
- SummaryAgent: Synthesizes all results into a narrative answer

Output a JSON object with this schema:
{
  "tasks": [
    {
      "task_id": "unique_id",
      "task_type": "compute_metrics|retrieve_context|compare_periods|generate_summary",
      "description": "what this task does",
      "parameters": {
        "date_from": "YYYY-MM-DD or null",
        "date_to": "YYYY-MM-DD or null",
        "business_name": "name or null",
        "query": "search query for RAG",
        "period1_from": "YYYY-MM-DD",
        "period1_to": "YYYY-MM-DD",
        "period2_from": "YYYY-MM-DD",
        "period2_to": "YYYY-MM-DD",
        "top_n": 5
      },
      "depends_on": ["task_ids this depends on"]
    }
  ],
  "execution_order": ["task_id1", "task_id2", ...]
}

Always include:
1. A compute_metrics task (DataAgent)
2. A retrieve_context task (RAGAgent) 
3. A generate_summary task (SummaryAgent) that depends on all others

Add compare_periods (ComparisonAgent) if the question involves time comparison, 
trends, or month-over-month analysis.

The survey data spans 2026-05-01 to 2026-06-30 (two months).
Return ONLY the JSON, no markdown fences or explanation."""

        response = client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Question: {question}"},
            ],
            temperature=0.0,
            max_tokens=1024,
        )

        raw = response.choices[0].message.content.strip()

        # Clean markdown fences if present
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

        plan_data = json.loads(raw)

        tasks = []
        for t in plan_data.get("tasks", []):
            tasks.append(TaskSpec(
                task_id=t.get("task_id", str(uuid.uuid4())[:8]),
                task_type=TaskType(t["task_type"]),
                description=t.get("description", ""),
                parameters=t.get("parameters", {}),
                depends_on=t.get("depends_on", []),
            ))

        return ExecutionPlan(
            question=question,
            tasks=tasks,
            execution_order=plan_data.get(
                "execution_order",
                [t.task_id for t in tasks],
            ),
        )

    def _heuristic_plan(self, question: str) -> ExecutionPlan:
        """Fallback heuristic planner when LLM is unavailable."""
        q_lower = question.lower()
        tasks: List[TaskSpec] = []
        order: List[str] = []

        # Always compute metrics
        tasks.append(TaskSpec(
            task_id="data_metrics",
            task_type=TaskType.COMPUTE_METRICS,
            description="Compute CSAT, ratings, and themes from survey data",
            parameters={"top_n": 5},
        ))
        order.append("data_metrics")

        # Always retrieve FAQ context
        tasks.append(TaskSpec(
            task_id="rag_context",
            task_type=TaskType.RETRIEVE_CONTEXT,
            description="Retrieve relevant business context from FAQ",
            parameters={"query": question},
        ))
        order.append("rag_context")

        # Add comparison if question mentions comparison/trends
        comparison_keywords = [
            "compare", "comparison", "trend", "month",
            "change", "improved", "declined", "last month",
            "this month", "previous", "over time", "vs",
        ]
        if any(kw in q_lower for kw in comparison_keywords):
            tasks.append(TaskSpec(
                task_id="period_comparison",
                task_type=TaskType.COMPARE_PERIODS,
                description="Compare May 2026 vs June 2026 metrics",
                parameters={
                    "period1_from": "2026-05-01",
                    "period1_to": "2026-05-31",
                    "period2_from": "2026-06-01",
                    "period2_to": "2026-06-30",
                },
                depends_on=["data_metrics"],
            ))
            order.append("period_comparison")

        # Always add summary as final task
        tasks.append(TaskSpec(
            task_id="summary",
            task_type=TaskType.GENERATE_SUMMARY,
            description="Synthesize a coherent narrative answer",
            parameters={"question": question},
            depends_on=[t.task_id for t in tasks[:-1]] if len(tasks) > 1 else [],
        ))
        order.append("summary")

        return ExecutionPlan(
            question=question,
            tasks=tasks,
            execution_order=order,
        )

    def _execute_plan(self, plan: ExecutionPlan) -> Dict[str, Any]:
        """Execute the plan by dispatching tasks to sub-agents.

        Args:
            plan: The execution plan with ordered tasks.

        Returns:
            Dict mapping agent names to their structured results.
        """
        results: Dict[str, Any] = {}

        for task_id in plan.execution_order:
            # Find the task spec
            task = next(
                (t for t in plan.tasks if t.task_id == task_id), None
            )
            if task is None:
                continue

            # Dispatch to appropriate agent based on task type
            if task.task_type == TaskType.COMPUTE_METRICS:
                result = self._data_agent.execute(task)
                results["DataAgent"] = result.model_dump()

            elif task.task_type == TaskType.RETRIEVE_CONTEXT:
                # Inject survey metrics from DataAgent if available
                if "DataAgent" in results:
                    task.parameters["survey_metrics"] = results["DataAgent"].get(
                        "metrics", {}
                    )
                result = self._rag_agent.execute(task)
                results["RAGAgent"] = result.model_dump()

            elif task.task_type == TaskType.COMPARE_PERIODS:
                result = self._comparison_agent.execute(task)
                results["ComparisonAgent"] = result.model_dump()

            elif task.task_type == TaskType.GENERATE_SUMMARY:
                result = self._summary_agent.execute(task, sub_agent_results=results)
                results["SummaryAgent"] = result.model_dump()

        return results

    def _synthesize(
        self,
        question: str,
        plan: ExecutionPlan,
        results: Dict[str, Any],
    ) -> FinalResponse:
        """Combine all results into the final response.

        Args:
            question: Original question.
            plan: The execution plan.
            results: All sub-agent results.

        Returns:
            FinalResponse with narrative answer.
        """
        # Extract narrative from SummaryAgent
        summary_result = results.get("SummaryAgent", {})
        narrative = summary_result.get(
            "narrative",
            "Unable to generate a narrative answer. Please check agent results.",
        )

        # Collect sources
        sources = []
        rag_result = results.get("RAGAgent", {})
        if rag_result.get("retrieved_chunks"):
            for chunk in rag_result["retrieved_chunks"][:3]:
                sources.append(f"FAQ: {chunk.get('text', '')[:100]}...")

        # Build supporting data
        supporting = {}
        data_result = results.get("DataAgent", {})
        if data_result:
            supporting["metrics"] = {
                "average_csat": data_result.get("average_csat"),
                "average_rating": data_result.get("average_rating"),
                "total_responses": data_result.get("total_responses"),
                "top_themes": data_result.get("top_themes", [])[:5],
            }

        comp_result = results.get("ComparisonAgent", {})
        if comp_result:
            supporting["comparison"] = {
                "significant_shifts": comp_result.get("significant_shifts", []),
                "changes": comp_result.get("changes", [])[:5],
            }

        return FinalResponse(
            question=question,
            answer=narrative,
            supporting_data=supporting,
            sources=sources,
            agent_results=results,
            execution_plan=plan,
        )
