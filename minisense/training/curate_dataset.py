#!/usr/bin/env python3
"""
Dataset Curation Script for Fine-Tuning.

Preprocesses, filters, and structures raw survey response data
(from survey_responses.json) into gold and silver standard training
datasets for fine-tuning a small classifier model (e.g. Mistral-7B).

Output format: JSONL files matching OpenAI / HuggingFace chat template schemas.

Dependencies: Only stdlib — no GPU or ML library imports required.
Run: python -m minisense.training.curate_dataset
"""

import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Dict, Any, List, Tuple

# Reproducibility
random.seed(42)

# ── 8 target classes ────────────────────────────────────────────────────────
CATEGORIES = [
    "Positive - Food Quality",
    "Negative - Food Quality",
    "Positive - Wait Time",
    "Negative - Wait Time",
    "Positive - Staff & Service",
    "Negative - Staff & Service",
    "Positive - Cleanliness",
    "Negative - Cleanliness",
]

SYSTEM_PROMPT = (
    "You are a survey feedback classifier. Categorize the user response "
    "into exactly one of these 8 sentiment + topic categories:\n"
    + "\n".join(f"- {cat}" for cat in CATEGORIES)
    + "\nRespond with only the category name."
)

# ── Keyword banks per topic ─────────────────────────────────────────────────
_TOPIC_KEYWORDS: Dict[str, List[str]] = {
    "Food Quality": [
        "food", "meal", "dish", "taste", "flavor", "delicious", "bland",
        "cook", "ingredient", "pasta", "soup", "bread", "coffee", "menu",
        "portion", "fresh", "stale", "overcooked", "undercooked", "greasy",
    ],
    "Wait Time": [
        "wait", "slow", "queue", "line", "fast", "quick", "prompt",
        "minutes", "hour", "seated", "served", "rush", "congestion",
    ],
    "Cleanliness": [
        "clean", "dirty", "hygiene", "restroom", "tidy", "filthy",
        "sanitize", "spotless", "grimy", "dust", "sticky", "smell",
    ],
    # Staff & Service is the catch-all; keywords improve precision
    "Staff & Service": [
        "staff", "server", "waiter", "employee", "rude", "friendly",
        "helpful", "polite", "professional", "customer service", "support",
        "manager", "receptionist", "service",
    ],
}


def classify_response(text: str, rating: int) -> str:
    """Deterministic classification of a survey response.

    Returns one of the 8 CATEGORIES strings.
    """
    text_lower = text.lower()

    # ── Sentiment from rating ───────────────────────────────────────────
    if rating >= 4:
        sentiment = "Positive"
    elif rating <= 2:
        sentiment = "Negative"
    else:
        # Neutral (rating == 3): decide by scanning text for strong signals
        neg_signals = ["terrible", "worst", "awful", "horrible", "never",
                       "waste", "disappointed", "rude", "disgusting"]
        pos_signals = ["great", "love", "excellent", "perfect", "amazing",
                       "outstanding", "fantastic", "wonderful"]
        neg_hits = sum(1 for w in neg_signals if w in text_lower)
        pos_hits = sum(1 for w in pos_signals if w in text_lower)
        sentiment = "Negative" if neg_hits > pos_hits else "Positive"

    # ── Topic by keyword match (first match wins) ───────────────────────
    best_topic = "Staff & Service"  # default
    best_score = 0
    for topic, keywords in _TOPIC_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score > best_score:
            best_score = score
            best_topic = topic

    return f"{sentiment} - {best_topic}"


def format_chatml(text: str, category: str) -> Dict[str, Any]:
    """Format an example into ChatML / OpenAI messages format."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
            {"role": "assistant", "content": category},
        ]
    }


def main() -> None:
    current_dir = Path(__file__).resolve().parent
    project_root = current_dir.parent
    survey_data_path = project_root / "data" / "survey_responses.json"
    output_dir = project_root / "data" / "fine_tuning"

    os.makedirs(output_dir, exist_ok=True)

    print(f"Reading survey data from {survey_data_path} ...")
    if not survey_data_path.exists():
        print(f"ERROR: Survey responses file not found at {survey_data_path}.")
        print("Run 'python -m minisense.data.generate_survey_data' first.")
        return

    with open(survey_data_path, "r", encoding="utf-8") as f:
        responses: List[Dict[str, Any]] = json.load(f)

    print(f"Loaded {len(responses):,} responses. Classifying ...")

    # ── Classify every response once (deterministic) ────────────────────
    labelled: List[Tuple[Dict[str, Any], str]] = []
    for resp in responses:
        cat = classify_response(resp["free_text"], resp["rating"])
        labelled.append((resp, cat))

    # ── Per-class distribution ──────────────────────────────────────────
    dist = Counter(cat for _, cat in labelled)
    print("\nCategory distribution in raw data:")
    for cat in CATEGORIES:
        print(f"  {cat:35s} {dist.get(cat, 0):>6,}")

    # ── Stratified split: gold (eval) + silver (train) ──────────────────
    by_class: Dict[str, List[Tuple[Dict[str, Any], str]]] = {c: [] for c in CATEGORIES}
    for item in labelled:
        by_class[item[1]].append(item)

    gold: List[Tuple[Dict[str, Any], str]] = []
    silver: List[Tuple[Dict[str, Any], str]] = []

    for cat in CATEGORIES:
        items = by_class[cat]
        random.shuffle(items)
        gold_n = min(375, len(items) // 5)
        silver_n = min(2125, len(items) - gold_n)
        gold.extend(items[:gold_n])
        silver.extend(items[gold_n : gold_n + silver_n])

    random.shuffle(gold)
    random.shuffle(silver)

    print(f"\nCurated dataset sizes:")
    print(f"  Gold  validation set : {len(gold):,} examples")
    print(f"  Silver training set  : {len(silver):,} examples")

    # ── Write JSONL ─────────────────────────────────────────────────────
    train_file = output_dir / "train.jsonl"
    val_file = output_dir / "val.jsonl"

    print(f"\nWriting training set  → {train_file}")
    with open(train_file, "w", encoding="utf-8") as f:
        for resp, cat in silver:
            f.write(json.dumps(format_chatml(resp["free_text"], cat)) + "\n")

    print(f"Writing validation set → {val_file}")
    with open(val_file, "w", encoding="utf-8") as f:
        for resp, cat in gold:
            f.write(json.dumps(format_chatml(resp["free_text"], cat)) + "\n")

    print(f"\n✓ Dataset curation complete. Files in: {output_dir}")


if __name__ == "__main__":
    main()
