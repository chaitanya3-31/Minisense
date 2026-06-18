"""
MiniSense — Main entry point.

Can be run as:
  1. CLI: python -m minisense.main --question "What are the top complaints?"
  2. API: python -m minisense.main --serve
  3. Demo: python -m minisense.main --demo
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from minisense import config


def run_demo():
    """Run a demonstration with sample questions."""
    from minisense.agents.orchestrator import OrchestratorAgent
    from minisense.rag.pipeline import RAGPipeline

    print("=" * 70)
    print("  MiniSense — Survey Analysis Agent Demo")
    print("=" * 70)

    # Initialize
    print("\n[1/3] Initializing RAG pipeline...")
    rag_pipeline = RAGPipeline()
    chunks = rag_pipeline.ingest()
    print(f"  → Ingested {len(chunks)} chunks from product FAQ")

    print("\n[2/3] Initializing Orchestrator Agent...")
    orchestrator = OrchestratorAgent(rag_pipeline=rag_pipeline)
    print("  → Orchestrator ready with 4 sub-agents: DataAgent, RAGAgent, ComparisonAgent, SummaryAgent")

    # Sample questions from the assessment
    questions = [
        "What are the top 3 complaints this month and how do they compare to last month?",
        "What is the overall CSAT score and how does it vary by business?",
        "What are the most praised aspects of customer experience?",
    ]

    print("\n[3/3] Processing sample questions...\n")

    for i, question in enumerate(questions, 1):
        print(f"\n{'─' * 60}")
        print(f"  Question {i}: {question}")
        print(f"{'─' * 60}")

        try:
            result = orchestrator.answer_sync(question)

            # Display execution plan
            if result.execution_plan:
                print(f"\n  Execution Plan ({len(result.execution_plan.tasks)} tasks):")
                for task in result.execution_plan.tasks:
                    print(f"    → [{task.task_type.value}] {task.description[:60]}")

            # Display answer
            print(f"\n  Answer:")
            print(f"  {result.answer[:500]}")

            # Display supporting data summary
            if result.supporting_data:
                print(f"\n  Supporting Data:")
                metrics = result.supporting_data.get("metrics", {})
                if metrics:
                    print(f"    CSAT: {metrics.get('average_csat', 'N/A')}")
                    print(f"    Rating: {metrics.get('average_rating', 'N/A')}")
                    print(f"    Responses: {metrics.get('total_responses', 'N/A')}")

            # Display sources
            if result.sources:
                print(f"\n  Sources:")
                for src in result.sources[:3]:
                    print(f"    • {src[:80]}...")

        except Exception as e:
            print(f"\n  Error: {e}")

    print(f"\n{'=' * 70}")
    print("  Demo complete!")
    print(f"{'=' * 70}")


def run_query(question: str):
    """Run a single query via CLI."""
    from minisense.agents.orchestrator import OrchestratorAgent
    from minisense.rag.pipeline import RAGPipeline

    # Initialize
    rag_pipeline = RAGPipeline()
    rag_pipeline.ingest()
    orchestrator = OrchestratorAgent(rag_pipeline=rag_pipeline)

    # Process question
    result = orchestrator.answer_sync(question)

    # Output as JSON
    output = {
        "question": result.question,
        "answer": result.answer,
        "supporting_data": result.supporting_data,
        "sources": result.sources,
    }

    print(json.dumps(output, indent=2, default=str))


def run_server():
    """Run the FastAPI server."""
    import uvicorn
    uvicorn.run(
        "minisense.api.app:app",
        host=config.HOST,
        port=config.PORT,
        reload=True,
    )


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="MiniSense — Survey Analysis Agent"
    )
    parser.add_argument(
        "--question", "-q",
        type=str,
        help="Ask a business question about survey data",
    )
    parser.add_argument(
        "--serve", "-s",
        action="store_true",
        help="Start the FastAPI server",
    )
    parser.add_argument(
        "--demo", "-d",
        action="store_true",
        help="Run demo with sample questions",
    )

    args = parser.parse_args()

    if args.serve:
        run_server()
    elif args.demo:
        run_demo()
    elif args.question:
        run_query(args.question)
    else:
        parser.print_help()
        print("\nExamples:")
        print('  python -m minisense.main --demo')
        print('  python -m minisense.main -q "What are the top complaints?"')
        print('  python -m minisense.main --serve')


if __name__ == "__main__":
    main()
