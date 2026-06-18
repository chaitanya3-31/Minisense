"""
RAG Pipeline Evaluation — 3 Sample Questions.

The assessment requires:
"Include 3 sample questions and show the retrieved chunks + final answer
for each. Briefly comment on where retrieval worked well and where it fell short."

This module runs the evaluation and generates a report.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

from minisense import config
from minisense.rag.pipeline import RAGPipeline


# ---------------------------------------------------------------------------
# Sample evaluation questions
# ---------------------------------------------------------------------------

EVALUATION_QUESTIONS = [
    {
        "id": 1,
        "question": "What is GreenLeaf Bistro's CSAT target and what happens when scores fall below it?",
        "expected_topics": ["CSAT", "target", "4.5", "root-cause review", "operations"],
        "category": "Direct FAQ lookup",
    },
    {
        "id": 2,
        "question": "How does the restaurant handle food quality complaints and what is the typical wait time during peak hours?",
        "expected_topics": ["complaints", "shift manager", "15 minutes", "peak hours", "15-20 minutes"],
        "category": "Multi-fact retrieval",
    },
    {
        "id": 3,
        "question": "What sustainability practices does GreenLeaf follow and do they offer catering for corporate events?",
        "expected_topics": ["sustainability", "catering", "corporate", "eco-friendly"],
        "category": "Cross-section retrieval",
    },
]


def evaluate_rag_pipeline(
    document_path: str | None = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Run the RAG evaluation with 3 sample questions.

    Args:
        document_path: Path to the FAQ document.
        top_k: Number of chunks to retrieve per query.

    Returns:
        Evaluation report dict with results and commentary.
    """
    doc_path = document_path or str(config.FAQ_DOCUMENT_PATH)

    # Initialize and ingest
    pipeline = RAGPipeline(document_path=doc_path)
    chunks = pipeline.ingest()

    report: Dict[str, Any] = {
        "pipeline_config": {
            "document_path": doc_path,
            "chunking_strategy": config.CHUNKING_STRATEGY,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "top_k": top_k,
            "total_chunks": len(chunks),
        },
        "chunks_overview": [
            {
                "chunk_id": c["chunk_id"],
                "size": len(c["text"]),
                "preview": c["text"][:80] + "...",
            }
            for c in chunks
        ],
        "evaluations": [],
    }

    for eval_q in EVALUATION_QUESTIONS:
        start = time.time()
        retrieved = pipeline.retrieve(eval_q["question"], top_k=top_k)
        elapsed = round(time.time() - start, 4)

        # Check topic coverage
        retrieved_text = " ".join(r["text"].lower() for r in retrieved)
        topics_found = [
            t for t in eval_q["expected_topics"]
            if t.lower() in retrieved_text
        ]
        topics_missed = [
            t for t in eval_q["expected_topics"]
            if t.lower() not in retrieved_text
        ]
        coverage = len(topics_found) / max(len(eval_q["expected_topics"]), 1)

        # Generate commentary
        commentary = _generate_commentary(
            eval_q, retrieved, topics_found, topics_missed, coverage
        )

        evaluation_result = {
            "question_id": eval_q["id"],
            "question": eval_q["question"],
            "category": eval_q["category"],
            "retrieval_time_sec": elapsed,
            "retrieved_chunks": [
                {
                    "chunk_id": r["chunk_id"],
                    "score": r.get("score", "N/A"),
                    "text": r["text"],
                }
                for r in retrieved
            ],
            "expected_topics": eval_q["expected_topics"],
            "topics_found": topics_found,
            "topics_missed": topics_missed,
            "topic_coverage": round(coverage * 100, 1),
            "commentary": commentary,
        }

        report["evaluations"].append(evaluation_result)

    # Overall summary
    avg_coverage = sum(
        e["topic_coverage"] for e in report["evaluations"]
    ) / len(report["evaluations"])

    report["overall_summary"] = {
        "average_topic_coverage": round(avg_coverage, 1),
        "total_questions_evaluated": len(report["evaluations"]),
        "pipeline_assessment": (
            "Strong" if avg_coverage >= 80
            else "Adequate" if avg_coverage >= 60
            else "Needs improvement"
        ),
    }

    return report


def _generate_commentary(
    question_info: Dict[str, Any],
    retrieved: List[Dict[str, Any]],
    topics_found: List[str],
    topics_missed: List[str],
    coverage: float,
) -> str:
    """Generate evaluator commentary on retrieval quality.

    Args:
        question_info: The evaluation question metadata.
        retrieved: Retrieved chunks.
        topics_found: Expected topics found in retrieved chunks.
        topics_missed: Expected topics missing from retrieved chunks.
        coverage: Topic coverage ratio.

    Returns:
        Commentary string.
    """
    parts = []

    # Where retrieval worked well
    if coverage >= 0.8:
        parts.append(
            f"STRENGTHS: Retrieval performed well for this {question_info['category']} "
            f"query, covering {len(topics_found)}/{len(topics_found) + len(topics_missed)} "
            f"expected topics. "
        )
        if topics_found:
            parts.append(
                f"The chunking strategy preserved key information about "
                f"{', '.join(topics_found[:3])}. "
            )
    elif coverage >= 0.5:
        parts.append(
            f"MIXED: Partial success — found {len(topics_found)} of "
            f"{len(topics_found) + len(topics_missed)} expected topics. "
        )

    # Where retrieval fell short
    if topics_missed:
        parts.append(
            f"GAPS: Failed to surface information about: {', '.join(topics_missed)}. "
        )
        if question_info["category"] == "Multi-fact retrieval":
            parts.append(
                "This is expected for multi-fact queries — sentence-aware chunking "
                "may place different facts in separate chunks, and the top-k "
                "results may not capture all relevant sections. Increasing top_k "
                "or using query decomposition could help."
            )
        elif question_info["category"] == "Cross-section retrieval":
            parts.append(
                "Cross-section queries spanning disparate FAQ sections are "
                "inherently challenging for embedding-based retrieval. "
                "Consider query expansion or multi-query retrieval strategies."
            )

    # Score commentary
    top_score = retrieved[0].get("score", 0) if retrieved else 0
    if isinstance(top_score, (int, float)) and top_score > 0.8:
        parts.append(
            f"Top retrieval score ({top_score:.3f}) indicates high relevance."
        )

    return " ".join(parts)


def print_evaluation_report(report: Dict[str, Any]) -> None:
    """Pretty-print the evaluation report."""
    print("=" * 70)
    print("  RAG Pipeline Evaluation Report")
    print("=" * 70)

    cfg = report["pipeline_config"]
    print(f"\n  Strategy: {cfg['chunking_strategy']}")
    print(f"  Chunk size: {cfg['chunk_size']} chars, Overlap: {cfg['chunk_overlap']} chars")
    print(f"  Total chunks: {cfg['total_chunks']}")
    print(f"  Top-K: {cfg['top_k']}")

    for eval_result in report["evaluations"]:
        print(f"\n{'─' * 60}")
        print(f"  Q{eval_result['question_id']}: {eval_result['question']}")
        print(f"  Category: {eval_result['category']}")
        print(f"  Coverage: {eval_result['topic_coverage']}%")
        print(f"  Time: {eval_result['retrieval_time_sec']}s")
        print(f"\n  Retrieved Chunks:")
        for chunk in eval_result["retrieved_chunks"][:3]:
            print(f"    [{chunk['chunk_id']}] score={chunk['score']}")
            # Show first 120 chars of each chunk
            preview = chunk["text"][:120].replace("\n", " ")
            print(f"    {preview}...")
        print(f"\n  Topics Found: {eval_result['topics_found']}")
        print(f"  Topics Missed: {eval_result['topics_missed']}")
        print(f"\n  Commentary: {eval_result['commentary']}")

    summary = report["overall_summary"]
    print(f"\n{'=' * 70}")
    print(f"  Overall Coverage: {summary['average_topic_coverage']}%")
    print(f"  Assessment: {summary['pipeline_assessment']}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    report = evaluate_rag_pipeline()
    print_evaluation_report(report)

    # Save report
    output_path = config.DATA_DIR / "rag_evaluation_report.json"
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n  Report saved to: {output_path}")
