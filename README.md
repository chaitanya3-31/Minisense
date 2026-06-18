# MiniSense — A Survey Analysis Agent

> Take-Home Technical Assessment: Build a small, runnable AI system that answers business questions about survey feedback using agents, sub-agents, and document-grounded RAG.

## Quick Start

```bash
cd minisense
pip install -r requirements.txt
cp .env.example .env  # Edit with your OPENAI_API_KEY

# Generate 100K survey records
python -m minisense.data.generate_survey_data

# Run demo
python -m minisense.main --demo

# Or start API server
python -m minisense.main --serve
```

## What's Inside

| Part | Status | Location |
|---|---|---|
| **Part 1** — Multi-Agent Pipeline | ✅ Complete | `minisense/agents/` |
| **Part 2** — RAG Pipeline + Evaluation | ✅ Complete | `minisense/rag/` + `minisense/evaluation/` |
| **Part 3** — Fine-Tuning Design | ✅ Complete | `minisense/docs/fine_tuning_design.md` |

See [`minisense/README.md`](minisense/README.md) for full documentation, architecture diagrams, design rationale, and RAG evaluation results.
