"""
Tool functions callable by agents.

These are concrete, deterministic functions that agents invoke via
tool-calling (function-calling) to compute exact metrics on survey data.
The assessment requires: "Show at least one example of tool calling from
within an agent (e.g., a compute_csat(responses) function the DataAgent calls)."
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from minisense.models.schemas import SurveyResponse


# ---------------------------------------------------------------------------
# Data loading utility
# ---------------------------------------------------------------------------

def load_survey_data(filepath: str) -> List[Dict[str, Any]]:
    """Load survey responses from a JSON file.

    Args:
        filepath: Path to the survey_responses.json file.

    Returns:
        List of survey response dictionaries.
    """
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Handle both {"responses": [...]} and bare [...] formats
    if isinstance(data, dict) and "responses" in data:
        return data["responses"]
    elif isinstance(data, list):
        return data
    else:
        raise ValueError(f"Unexpected JSON structure in {filepath}")


# ---------------------------------------------------------------------------
# Tool: compute_csat
# ---------------------------------------------------------------------------

def compute_csat(
    responses: List[Dict[str, Any]],
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    business_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute CSAT (Customer Satisfaction) metrics from survey responses.

    This is the primary tool-calling example required by the assessment.
    The DataAgent calls this function to compute exact CSAT scores.

    Args:
        responses: List of survey response dicts.
        date_from: Optional start date filter (YYYY-MM-DD).
        date_to: Optional end date filter (YYYY-MM-DD).
        business_name: Optional filter by business name.

    Returns:
        Dict with CSAT metrics including average, distribution, and count.
    """
    filtered = _filter_responses(responses, date_from, date_to, business_name)

    if not filtered:
        return {
            "average_csat": 0.0,
            "total_responses": 0,
            "csat_distribution": {},
            "promoters_pct": 0.0,
            "detractors_pct": 0.0,
            "date_range": {"from": date_from, "to": date_to},
        }

    csat_scores = [r.get("csat_score", r.get("rating", 0)) for r in filtered]
    total = len(csat_scores)
    avg_csat = sum(csat_scores) / total

    # Distribution
    dist = Counter(csat_scores)
    csat_distribution = {str(k): v for k, v in sorted(dist.items())}

    # Promoters (4-5) vs Detractors (1-2)
    promoters = sum(1 for s in csat_scores if s >= 4)
    detractors = sum(1 for s in csat_scores if s <= 2)

    return {
        "average_csat": round(avg_csat, 3),
        "total_responses": total,
        "csat_distribution": csat_distribution,
        "promoters_pct": round(promoters / total * 100, 2),
        "detractors_pct": round(detractors / total * 100, 2),
        "date_range": {
            "from": date_from or min(r["date"] for r in filtered),
            "to": date_to or max(r["date"] for r in filtered),
        },
    }


# ---------------------------------------------------------------------------
# Tool: compute_average_rating
# ---------------------------------------------------------------------------

def compute_average_rating(
    responses: List[Dict[str, Any]],
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    business_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute average rating and rating distribution.

    Args:
        responses: List of survey response dicts.
        date_from: Optional start date filter.
        date_to: Optional end date filter.
        business_name: Optional business filter.

    Returns:
        Dict with average rating, distribution, and count.
    """
    filtered = _filter_responses(responses, date_from, date_to, business_name)

    if not filtered:
        return {"average_rating": 0.0, "total_responses": 0, "distribution": {}}

    ratings = [r["rating"] for r in filtered]
    total = len(ratings)
    avg = sum(ratings) / total
    dist = Counter(ratings)

    return {
        "average_rating": round(avg, 3),
        "total_responses": total,
        "distribution": {str(k): v for k, v in sorted(dist.items())},
    }


# ---------------------------------------------------------------------------
# Tool: extract_top_themes
# ---------------------------------------------------------------------------

def extract_top_themes(
    responses: List[Dict[str, Any]],
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    business_name: Optional[str] = None,
    top_n: int = 5,
) -> Dict[str, Any]:
    """Extract top complaint/praise themes from free-text responses using
    keyword frequency analysis.

    Args:
        responses: List of survey response dicts.
        date_from: Optional start date filter.
        date_to: Optional end date filter.
        business_name: Optional business filter.
        top_n: Number of top themes to return.

    Returns:
        Dict with top positive and negative themes, counts, and examples.
    """
    filtered = _filter_responses(responses, date_from, date_to, business_name)

    # Theme keyword mapping
    theme_keywords: Dict[str, List[str]] = {
        "Food Quality": [
            "food", "meal", "dish", "taste", "flavor", "fresh", "stale",
            "delicious", "bland", "overcooked", "undercooked", "menu",
            "portion", "ingredient", "recipe", "cuisine",
        ],
        "Wait Time": [
            "wait", "slow", "fast", "quick", "delay", "long time",
            "minutes", "took forever", "prompt", "speedy", "queue",
            "line", "waited", "waiting",
        ],
        "Staff & Service": [
            "staff", "server", "waiter", "waitress", "employee", "rude",
            "friendly", "helpful", "attentive", "polite", "service",
            "manager", "team", "courteous", "unprofessional",
        ],
        "Cleanliness": [
            "clean", "dirty", "hygiene", "sanitary", "mess", "tidy",
            "spotless", "filthy", "bathroom", "restroom", "neat",
        ],
        "Pricing & Value": [
            "price", "expensive", "cheap", "value", "worth", "cost",
            "overpriced", "affordable", "money", "bill", "charge",
            "deal", "budget",
        ],
        "Ambiance & Environment": [
            "ambiance", "atmosphere", "music", "decor", "noise", "loud",
            "quiet", "cozy", "comfortable", "vibe", "lighting",
            "seating", "crowd", "space",
        ],
        "Product Quality": [
            "product", "equipment", "quality", "broken", "defective",
            "excellent", "workout", "facility", "machine", "gear",
            "class", "session",
        ],
        "Customer Service": [
            "customer service", "support", "help", "resolve", "complaint",
            "response", "follow up", "feedback", "care", "attention",
            "listen", "apologize",
        ],
    }

    # Count themes in negative vs positive responses
    negative_themes: Counter = Counter()
    positive_themes: Counter = Counter()
    neutral_themes: Counter = Counter()
    theme_examples: Dict[str, List[str]] = defaultdict(list)

    for resp in filtered:
        text = resp.get("free_text", "").lower()
        rating = resp.get("rating", 3)

        for theme, keywords in theme_keywords.items():
            if any(kw in text for kw in keywords):
                if rating <= 2:
                    negative_themes[theme] += 1
                elif rating >= 4:
                    positive_themes[theme] += 1
                else:
                    neutral_themes[theme] += 1

                # Store a few example texts per theme
                if len(theme_examples[theme]) < 3:
                    theme_examples[theme].append(resp.get("free_text", "")[:150])

    return {
        "top_complaints": [
            {"theme": t, "count": c, "examples": theme_examples.get(t, [])}
            for t, c in negative_themes.most_common(top_n)
        ],
        "top_praises": [
            {"theme": t, "count": c, "examples": theme_examples.get(t, [])}
            for t, c in positive_themes.most_common(top_n)
        ],
        "neutral_themes": [
            {"theme": t, "count": c}
            for t, c in neutral_themes.most_common(top_n)
        ],
        "total_analyzed": len(filtered),
    }


# ---------------------------------------------------------------------------
# Tool: count_responses
# ---------------------------------------------------------------------------

def count_responses(
    responses: List[Dict[str, Any]],
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    business_name: Optional[str] = None,
    group_by: Optional[str] = None,
) -> Dict[str, Any]:
    """Count responses with optional grouping.

    Args:
        responses: List of survey response dicts.
        date_from: Optional start date filter.
        date_to: Optional end date filter.
        business_name: Optional business filter.
        group_by: Optional field to group by (e.g., "business_name", "response_channel").

    Returns:
        Dict with total count and optional breakdown.
    """
    filtered = _filter_responses(responses, date_from, date_to, business_name)
    total = len(filtered)

    result: Dict[str, Any] = {"total_responses": total}

    if group_by and filtered:
        groups: Counter = Counter()
        for r in filtered:
            key = r.get(group_by, "unknown")
            groups[key] += 1
        result["breakdown"] = dict(groups.most_common())

    return result


# ---------------------------------------------------------------------------
# Tool: compare_periods
# ---------------------------------------------------------------------------

def compare_periods(
    responses: List[Dict[str, Any]],
    period1_from: str,
    period1_to: str,
    period2_from: str,
    period2_to: str,
    business_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare metrics between two time periods.

    Args:
        responses: List of survey response dicts.
        period1_from: Start date of period 1.
        period1_to: End date of period 1.
        period2_from: Start date of period 2.
        period2_to: End date of period 2.
        business_name: Optional business filter.

    Returns:
        Dict with metrics for both periods and computed deltas.
    """
    p1 = _filter_responses(responses, period1_from, period1_to, business_name)
    p2 = _filter_responses(responses, period2_from, period2_to, business_name)

    p1_csat = compute_csat(responses, period1_from, period1_to, business_name)
    p2_csat = compute_csat(responses, period2_from, period2_to, business_name)

    p1_themes = extract_top_themes(responses, period1_from, period1_to, business_name)
    p2_themes = extract_top_themes(responses, period2_from, period2_to, business_name)

    # Compute deltas
    csat_delta = round(p2_csat["average_csat"] - p1_csat["average_csat"], 3)
    count_delta = p2_csat["total_responses"] - p1_csat["total_responses"]
    promoter_delta = round(
        p2_csat["promoters_pct"] - p1_csat["promoters_pct"], 2
    )
    detractor_delta = round(
        p2_csat["detractors_pct"] - p1_csat["detractors_pct"], 2
    )

    # Identify significant changes
    significant_shifts = []
    if abs(csat_delta) >= 0.2:
        direction = "improved" if csat_delta > 0 else "declined"
        significant_shifts.append(
            f"CSAT {direction} by {abs(csat_delta):.2f} "
            f"(from {p1_csat['average_csat']:.2f} to {p2_csat['average_csat']:.2f})"
        )
    if abs(promoter_delta) >= 3.0:
        direction = "increased" if promoter_delta > 0 else "decreased"
        significant_shifts.append(
            f"Promoter percentage {direction} by {abs(promoter_delta):.1f}%"
        )
    if abs(detractor_delta) >= 3.0:
        direction = "increased" if detractor_delta > 0 else "decreased"
        significant_shifts.append(
            f"Detractor percentage {direction} by {abs(detractor_delta):.1f}%"
        )

    return {
        "period_1": {
            "date_range": {"from": period1_from, "to": period1_to},
            "csat": p1_csat,
            "themes": p1_themes,
        },
        "period_2": {
            "date_range": {"from": period2_from, "to": period2_to},
            "csat": p2_csat,
            "themes": p2_themes,
        },
        "deltas": {
            "csat_delta": csat_delta,
            "response_count_delta": count_delta,
            "promoter_pct_delta": promoter_delta,
            "detractor_pct_delta": detractor_delta,
        },
        "significant_shifts": significant_shifts,
    }


# ---------------------------------------------------------------------------
# Internal helper: filter responses by date range and business
# ---------------------------------------------------------------------------

def _filter_responses(
    responses: List[Dict[str, Any]],
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    business_name: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Filter responses by date range and/or business name.

    Args:
        responses: Raw list of response dicts.
        date_from: Optional inclusive start date (YYYY-MM-DD).
        date_to: Optional inclusive end date (YYYY-MM-DD).
        business_name: Optional case-insensitive business name filter.

    Returns:
        Filtered list of response dicts.
    """
    filtered = responses

    if business_name:
        bname_lower = business_name.lower()
        filtered = [
            r for r in filtered
            if r.get("business_name", "").lower() == bname_lower
        ]

    if date_from:
        filtered = [r for r in filtered if r.get("date", "") >= date_from]

    if date_to:
        filtered = [r for r in filtered if r.get("date", "") <= date_to]

    return filtered
