"""
ComparisonAgent — Compares two time periods and surfaces significant changes.

Responsibilities:
- Compare two time periods side-by-side
- Surface significant changes in CSAT, themes, volume
- Returns structured ComparisonResult (not free-form text)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from minisense import config
from minisense.agents.tools import compare_periods, load_survey_data
from minisense.models.schemas import ComparisonResult, TaskSpec


class ComparisonAgent:
    """Agent that compares survey metrics between two time periods.

    Uses the compare_periods tool to compute deltas and identify
    significant shifts. Returns structured ComparisonResult.
    """

    AGENT_NAME = "ComparisonAgent"

    def __init__(self, survey_data_path: Optional[str] = None):
        """Initialize ComparisonAgent with survey data.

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

    def execute(self, task: TaskSpec) -> ComparisonResult:
        """Execute a comparison task.

        Expected parameters:
            - period1_from: str (YYYY-MM-DD)
            - period1_to: str (YYYY-MM-DD)
            - period2_from: str (YYYY-MM-DD)
            - period2_to: str (YYYY-MM-DD)
            - business_name: Optional[str]

        Args:
            task: Structured task specification from the Orchestrator.

        Returns:
            ComparisonResult with period metrics, deltas, and shifts.
        """
        params = task.parameters

        # Extract period boundaries (with sensible defaults for 2-month data)
        period1_from = params.get("period1_from", "2026-05-01")
        period1_to = params.get("period1_to", "2026-05-31")
        period2_from = params.get("period2_from", "2026-06-01")
        period2_to = params.get("period2_to", "2026-06-30")
        business_name = params.get("business_name")

        try:
            # Tool call: compare_periods
            comparison = compare_periods(
                self.responses,
                period1_from=period1_from,
                period1_to=period1_to,
                period2_from=period2_from,
                period2_to=period2_to,
                business_name=business_name,
            )

            # Build structured change descriptions
            changes = []

            # CSAT change
            deltas = comparison.get("deltas", {})
            if deltas.get("csat_delta", 0) != 0:
                direction = "improved" if deltas["csat_delta"] > 0 else "declined"
                changes.append({
                    "metric": "CSAT",
                    "direction": direction,
                    "magnitude": abs(deltas["csat_delta"]),
                    "period1_value": comparison["period_1"]["csat"]["average_csat"],
                    "period2_value": comparison["period_2"]["csat"]["average_csat"],
                })

            # Volume change
            if deltas.get("response_count_delta", 0) != 0:
                direction = "increased" if deltas["response_count_delta"] > 0 else "decreased"
                changes.append({
                    "metric": "Response Volume",
                    "direction": direction,
                    "magnitude": abs(deltas["response_count_delta"]),
                    "period1_value": comparison["period_1"]["csat"]["total_responses"],
                    "period2_value": comparison["period_2"]["csat"]["total_responses"],
                })

            # Theme shifts
            p1_complaints = {
                t["theme"]: t["count"]
                for t in comparison["period_1"]["themes"].get("top_complaints", [])
            }
            p2_complaints = {
                t["theme"]: t["count"]
                for t in comparison["period_2"]["themes"].get("top_complaints", [])
            }

            for theme in set(list(p1_complaints.keys()) + list(p2_complaints.keys())):
                p1_count = p1_complaints.get(theme, 0)
                p2_count = p2_complaints.get(theme, 0)
                if p1_count > 0 and p2_count > 0:
                    pct_change = ((p2_count - p1_count) / p1_count) * 100
                    if abs(pct_change) >= 10:
                        changes.append({
                            "metric": f"Complaint: {theme}",
                            "direction": "increased" if pct_change > 0 else "decreased",
                            "magnitude": round(abs(pct_change), 1),
                            "period1_value": p1_count,
                            "period2_value": p2_count,
                        })

            return ComparisonResult(
                task_id=task.task_id,
                agent=self.AGENT_NAME,
                period_1=comparison["period_1"],
                period_2=comparison["period_2"],
                changes=changes,
                significant_shifts=comparison.get("significant_shifts", []),
                summary_stats=deltas,
                success=True,
            )

        except Exception as e:
            return ComparisonResult(
                task_id=task.task_id,
                agent=self.AGENT_NAME,
                success=False,
                error=str(e),
            )
