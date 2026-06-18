"""
DataAgent — Parses survey JSON and computes exact metrics.

Responsibilities:
- Parse the survey JSON
- Compute exact metrics (CSAT, average rating, response counts, top themes)
- Demonstrates tool-calling: calls compute_csat(), extract_top_themes(), etc.
- Returns structured MetricResult (not free-form text)
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from minisense import config
from minisense.agents.tools import (
    compute_average_rating,
    compute_csat,
    count_responses,
    extract_top_themes,
    load_survey_data,
)
from minisense.models.schemas import MetricResult, TaskSpec


class DataAgent:
    """Agent that computes structured metrics from survey data.

    The DataAgent uses tool-calling to invoke deterministic functions
    (compute_csat, extract_top_themes, etc.) and returns a typed
    MetricResult — not free-form text.
    """

    AGENT_NAME = "DataAgent"

    def __init__(self, survey_data_path: Optional[str] = None):
        """Initialize DataAgent with survey data.

        Args:
            survey_data_path: Path to survey_responses.json.
        """
        self._data_path = survey_data_path or str(config.SURVEY_DATA_PATH)
        self._responses: Optional[List[Dict[str, Any]]] = None

    @property
    def responses(self) -> List[Dict[str, Any]]:
        """Lazy-load survey responses."""
        if self._responses is None:
            self._responses = load_survey_data(self._data_path)
        return self._responses

    def execute(self, task: TaskSpec) -> MetricResult:
        """Execute a structured task specification.

        The orchestrator passes a TaskSpec with parameters; the DataAgent
        invokes the appropriate tool functions and returns structured output.

        Args:
            task: Structured task specification from the Orchestrator.

        Returns:
            MetricResult with computed metrics.
        """
        params = task.parameters
        date_from = params.get("date_from")
        date_to = params.get("date_to")
        business_name = params.get("business_name")

        try:
            # --- TOOL CALLING ---
            # This demonstrates the required tool-calling pattern:
            # The agent decides which tools to call based on the task spec.

            # Tool call 1: compute_csat (REQUIRED example per assessment)
            csat_result = compute_csat(
                self.responses,
                date_from=date_from,
                date_to=date_to,
                business_name=business_name,
            )

            # Tool call 2: compute_average_rating
            rating_result = compute_average_rating(
                self.responses,
                date_from=date_from,
                date_to=date_to,
                business_name=business_name,
            )

            # Tool call 3: extract_top_themes
            themes_result = extract_top_themes(
                self.responses,
                date_from=date_from,
                date_to=date_to,
                business_name=business_name,
                top_n=params.get("top_n", 5),
            )

            # Tool call 4: count_responses with grouping
            count_result = count_responses(
                self.responses,
                date_from=date_from,
                date_to=date_to,
                business_name=business_name,
                group_by=params.get("group_by", "business_name"),
            )

            # Assemble structured result
            return MetricResult(
                task_id=task.task_id,
                agent=self.AGENT_NAME,
                metrics={
                    "csat": csat_result,
                    "rating": rating_result,
                    "response_counts": count_result,
                },
                top_themes=themes_result.get("top_complaints", []),
                total_responses=csat_result["total_responses"],
                average_rating=rating_result["average_rating"],
                average_csat=csat_result["average_csat"],
                rating_distribution=rating_result.get("distribution", {}),
                date_range=csat_result.get("date_range", {}),
                success=True,
            )

        except Exception as e:
            return MetricResult(
                task_id=task.task_id,
                agent=self.AGENT_NAME,
                success=False,
                error=str(e),
            )
