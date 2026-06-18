# MiniSense — A Survey Analysis Agent

A runnable AI system that answers business questions about survey feedback using a **multi-agent architecture**, **document-grounded RAG**, and **structured tool calling**.

---

## Architecture Overview

```
                          ┌──────────────┐
                          │  User Query  │
                          └──────┬───────┘
                                 │
                     ┌───────────▼───────────┐
                     │  Orchestrator Agent    │
                     │  (Planner + Router)    │
                     └───────────┬───────────┘
                                 │
            ┌────────────────────┼────────────────────┐
            │                    │                     │
   ┌────────▼────────┐  ┌───────▼────────┐  ┌────────▼────────┐
   │   DataAgent      │  │   RAGAgent     │  │ ComparisonAgent │
   │ (Survey Metrics) │  │ (FAQ Context)  │  │ (Period Delta)  │
   └────────┬────────┘  └───────┬────────┘  └────────┬────────┘
            │                    │                     │
            └────────────────────┼─────────────────────┘
                                 │
                     ┌───────────▼───────────┐
                     │   SummaryAgent        │
                     │   (Narrative Writer)  │
                     └───────────┬───────────┘
                                 │
                     ┌───────────▼───────────┐
                     │   Final Response      │
                     │  (Narrative + Data)   │
                     └───────────────────────┘
```

### Key Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Agent framework | Plain Python + OpenAI function-calling | Maximum transparency; no framework magic obscuring the agent contract |
| Inter-agent contract | Typed `TaskSpec` → Typed `*Result` | Structured I/O prevents prompt drift; every sub-agent returns a Pydantic model |
| Tool calling | `compute_csat()`, `extract_top_themes()`, etc. | DataAgent invokes deterministic Python functions, not LLM calls, for exact metrics |
| Chunking strategy | Sentence-aware (FAQ Q&A boundaries) | Preserves Q/A coherence; fixed-size would split answers mid-sentence |
| Vector store | ChromaDB local | Zero-config, persistent, supports both OpenAI and sentence-transformer embeddings |
| Orchestrator planning | LLM-based with heuristic fallback | Gracefully degrades if API is unavailable |

---

## Quick Start

### 1. Prerequisites

- Python 3.10+
- An OpenAI API key (for LLM planning + summary generation)

### 2. Setup

```bash
# Clone and enter
cd minisense

# Install dependencies
pip install -r requirements.txt

# Configure API key
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=your-key-here
```

### 3. Generate Survey Data

```bash
python -m minisense.data.generate_survey_data
# → Creates minisense/data/survey_responses.json (100K records, ~28MB)
```

### 4. Run

**CLI — single question:**
```bash
python -m minisense.main -q "What are the top 3 complaints this month?"
```

**CLI — demo with 3 sample questions:**
```bash
python -m minisense.main --demo
```

**FastAPI server:**
```bash
python -m minisense.main --serve
# → http://localhost:8000/docs for interactive API docs
```

**API usage:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the top complaints and how do they compare month over month?"}'
```

### 5. Run RAG Evaluation

```bash
python -m minisense.evaluation.rag_evaluation
# → Prints evaluation report + saves JSON to minisense/data/rag_evaluation_report.json
```

---

## Part 1 — Multi-Agent Pipeline

### Orchestrator Agent
- Receives natural language questions
- Decomposes into structured `TaskSpec` objects (not raw text)
- Routes to sub-agents based on task type
- Synthesizes final narrative from structured results

### Sub-Agents

| Agent | Input | Output | Tool Calling |
|---|---|---|---|
| **DataAgent** | `TaskSpec(COMPUTE_METRICS)` | `MetricResult` (JSON) | `compute_csat()`, `extract_top_themes()`, `compute_average_rating()`, `count_responses()` |
| **RAGAgent** | `TaskSpec(RETRIEVE_CONTEXT)` | `RetrievalResult` (JSON) | Vector store `.retrieve()` |
| **ComparisonAgent** | `TaskSpec(COMPARE_PERIODS)` | `ComparisonResult` (JSON) | `compare_periods()` |
| **SummaryAgent** | `TaskSpec(GENERATE_SUMMARY)` + all prior results | `SummaryResult` (JSON) | LLM chat completion |

### Tool Calling Example

The DataAgent demonstrates tool calling by invoking `compute_csat(responses)`:

```python
# From agents/data_agent.py — execute() method:
csat_result = compute_csat(
    self.responses,
    date_from=date_from,
    date_to=date_to,
    business_name=business_name,
)
```

This is a deterministic function (not an LLM call) that returns exact metrics:
```json
{
  "average_csat": 3.689,
  "total_responses": 100000,
  "promoters_pct": 63.60,
  "detractors_pct": 17.92,
  "csat_distribution": {"1": 7102, "2": 10822, "3": 18476, "4": 33308, "5": 30292}
}
```

---

## Part 2 — RAG Pipeline

### Chunking Strategy: Sentence-Aware (Justified)

We chose **sentence-aware chunking** over fixed-size or semantic because:

1. **Q&A boundary preservation** — FAQ documents have natural Q&A pairs. Fixed-size splits (e.g., every 300 chars) would break an answer away from its question, degrading retrieval. Sentence-aware chunking keeps each Q&A together as a semantic unit.

2. **No mid-sentence splits** — When a Q&A block exceeds the chunk size, we split on sentence boundaries, not character counts. This prevents half-thoughts in retrieved context.

3. **Practical simplicity** — Semantic chunking (embedding-distance–based segmentation) adds inference cost at ingest time and offers marginal improvement for well-structured FAQ text. Sentence-aware gives 90% of the benefit at 10% of the complexity.

### Pipeline Stages

1. **Ingest** — Read FAQ text → sentence-aware chunk → embed via OpenAI `text-embedding-3-small` → store in ChromaDB
2. **Retrieve** — Given a query, retrieve top-k chunks by cosine similarity
3. **Integrate** — Format retrieved chunks + structured survey metrics into a unified prompt context

### Evaluation: 3 Sample Questions

| # | Question | Category | Coverage | Commentary |
|---|---|---|---|---|
| 1 | "What is GreenLeaf Bistro's CSAT target and what happens when scores fall below it?" | Direct lookup | **100%** | All 5 expected topics found. Sentence-aware chunking kept CSAT target + escalation policy in same chunk. |
| 2 | "How does the restaurant handle food quality complaints and what is the typical wait time during peak hours?" | Multi-fact | **80%** | 4/5 topics found. The "15–20 minutes" detail was in a separate chunk that ranked just outside top-3. Increasing `top_k` to 5 captures it. |
| 3 | "What sustainability practices does GreenLeaf follow and do they offer catering for corporate events?" | Cross-section | **50%** | Sustainability and catering chunks retrieved, but "corporate" and "eco-friendly" terms weren't in top results. Cross-section queries spanning disparate FAQ sections are inherently hard for single-query embedding retrieval; query decomposition would help. |

**Overall: 76.7% topic coverage — Adequate.** Direct lookups work excellently; multi-fact queries benefit from higher `top_k`; cross-section queries would benefit from multi-query retrieval or query expansion strategies.

---

## Part 3 — Fine-Tuning Design (Questions 4–9 Answers)

To scale omniSense to process 10,000 survey responses per day, we replace our frontier GPT-4o pipeline with an optimized, fine-tuned smaller model. The fine-tuning design and production deployment strategy are detailed below.

### 4. Data Strategy: Dataset Curation & Volume
To build a dataset for our 8-class classification task, we employ a semi-supervised **distillation loop** using GPT-4o:
- **Silver Training Labels**: We sample 30,000 historical survey responses. Using logprobs, we filter out low-confidence classifications, retaining approximately 20,000 high-confidence examples.
- **Gold Validation Set**: Human annotators label a subset of 3,000 examples (exactly 375 per class). This gold-standard dataset is used strictly for validation and final evaluation.
- **Volume Estimation**: We target **20,000 training examples** (approx. 2,500 examples per class). This volume is sufficient to transition the model from broad instruction-following to strict, constraint-driven schema output without regression.

### 5. Base Model & Adaptation Technique
We select **Mistral-7B-Instruct-v0.3** (or the lightweight **Qwen2.5-1.5B-Instruct** for lower latency budgets) as our base model. Both are commercially permissive and have strong instruction-following baselines.

For adaptation, we choose **QLoRA (4-bit quantized Low-Rank Adaptation)**:
- **Quantization**: NF4 (NormalFloat 4) quantization keeps GPU memory under 16GB, enabling training on cheap commodity GPUs (like NVIDIA T4 or A10G) instead of costly A100s.
- **LoRA Configuration**:
  - **Rank ($r$)**: 16. A rank of 16 provides enough capacity to learn style-specific mapping (converting free text to single-word labels) without overfitting.
  - **Alpha ($\alpha$)**: 32. Keeping $\alpha = 2 \times r$ stabilizes the weight scaling during gradient updates.
  - **Target Modules**: All linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`). Adapting all layers prevents performance degradation commonly seen when only modifying attention heads.

Full fine-tuning is rejected because it is prone to catastrophic forgetting, requires significantly more training time, and increases storage footprints from ~50MB (adapter files) to 15GB (full model weights).

### 6. Training Pipeline & Infrastructure
We utilize Hugging Face's **TRL (Transformer Reinforcement Learning)** and the **SFTTrainer** for our core pipeline. For large-scale distributed training on multiple GPUs, we wrap this in **LLaMA-Factory** or **Axolotl** via YAML-driven configurations.

The training job is structured with the following parameters:
- **Learning Rate**: $2 \times 10^{-4}$ with a Cosine Annealing scheduler.
- **Warmup Ratio**: 0.03 (helps stabilize training in the initial steps).
- **Batch Size**: Effective batch size of 32 (micro-batch size 8 with gradient accumulation steps 4).
- **Epochs**: 3 epochs, checkpointing and evaluating at the end of each epoch.
- **Sequence Length**: Truncated to 512 tokens (covers 99% of raw surveys).

### 7. Evaluation & Production Release Gate
We track the following metrics on our gold-labeled validation set:
1. **Macro-averaged F1-Score** (Primary metric): Balances precision and recall across all 8 classes, preventing the model from ignoring minority classes.
2. **Per-class Precision and Recall**: Highlights specific failure modes (e.g., confusing Negative - Wait Time with Negative - Service).
3. **Inference Latency (p50 and p99)**: To verify real-time API SLA compliance.

#### Production Release Criteria (Go/No-Go Gate)
The fine-tuned adapter is approved to replace the frontier model if and only if:
- **Macro F1 Score** is $\ge 0.93$ (GPT-4o benchmark is 0.95).
- **Per-Class F1 Score** is $\ge 0.88$ for all individual categories.
- **Shadow Deployment Pass**: The model must run in "shadow mode" (processing real traffic parallel to GPT-4o) for 72 hours, achieving a $\ge 98\%$ agreement rate with GPT-4o on high-confidence predictions.

### 8. Serving Infrastructure & Router Integration
We serve the model using **vLLM**, which natively supports dynamic multi-adapter loading using specialized kernels like Punica/SGMV. This allows us to run multiple specialized adapters on top of a single, shared base model:

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
    --enable-lora \
    --lora-modules survey_classifier=/models/adapters/survey_classifier
```

The orchestrator server uses a dynamic routing scheme:
- **General Routes** (e.g., summary generation) bypass the adapter and execute on the base model directly.
- **Classification Route** directs the request to the active adapter by setting the `model` parameter in the API call, ensuring zero disruption to other routes.

### 9. Future Proofing & Input Agnosticism
To ensure the pipeline is robust against business changes (such as adding a 9th category or modifying prompt styles):
- **Schema-Driven Prompting**: System prompts and label options are never hardcoded in training scripts. They are defined in a central JSON schema configuration:
  ```json
  {
    "system_prompt": "You are a survey feedback classifier...",
    "valid_categories": ["Positive - Food Quality", "Negative - Food Quality", ...]
  }
  ```
- **ChatML Schema**: Datasets are stored in standard ChatML/OpenAI format `{"messages": [...]}`. This decoupling ensures the exact training dataset can be reused to fine-tune future generations of models (e.g., Llama-4 or Qwen-3) without rewriting ingestion scripts.
- **Dynamic Routing Registries**: Adapters are version-controlled and retrieved dynamically from a central registry (such as MLflow or a private Hugging Face Hub), making rollbacks or model swaps a single-line configuration change.

For the full detailed system design, refer to the [`docs/fine_tuning_design.md`](docs/fine_tuning_design.md) file.

---

## Project Structure

```
minisense/
├── agents/
│   ├── orchestrator.py      # Top-level planner + router
│   ├── data_agent.py        # Survey metrics computation
│   ├── rag_agent.py         # FAQ context retrieval
│   ├── comparison_agent.py  # Period-over-period comparison
│   ├── summary_agent.py     # Narrative synthesis (LLM)
│   └── tools.py             # Deterministic tool functions
├── rag/
│   ├── chunker.py           # 3 chunking strategies
│   ├── vector_store.py      # ChromaDB wrapper
│   └── pipeline.py          # Ingest → Retrieve → Integrate
├── models/
│   └── schemas.py           # Pydantic models (TaskSpec, *Result, etc.)
├── api/
│   └── app.py               # FastAPI application
├── evaluation/
│   └── rag_evaluation.py    # RAG eval with 3 sample questions
├── data/
│   ├── generate_survey_data.py  # Data generator script
│   ├── survey_responses.json    # 100K survey records
│   └── product_faq.txt          # Expanded FAQ (~970 words)
├── docs/
│   └── fine_tuning_design.md    # Part 3 writeup
├── config.py                # Central configuration
├── main.py                  # CLI entry point
├── requirements.txt
└── .env.example
```

---

## Configuration

All settings are configurable via environment variables or `.env`:

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | Required for LLM planning + summarization |
| `LLM_MODEL` | `gpt-4o-mini` | Model for orchestrator planning + summary |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model for RAG |
| `CHUNK_SIZE` | `300` | Target chunk size in characters |
| `CHUNK_OVERLAP` | `50` | Overlap between consecutive chunks |
| `TOP_K` | `5` | Number of chunks to retrieve |
| `CHUNKING_STRATEGY` | `sentence_aware` | Options: `fixed_size`, `sentence_aware`, `semantic` |

---

## Design Tradeoffs & Pragmatic Decisions

1. **No LangChain/LangGraph dependency** — Used plain Python + OpenAI API for transparency. The agent contract is explicit `TaskSpec` → `*Result` Pydantic models, not hidden in framework internals.

2. **Heuristic fallback planner** — If the LLM is unavailable (no API key, rate limit), the orchestrator falls back to a keyword-based heuristic planner. This ensures the system runs in demo mode without an API key.

3. **Local-first RAG** — ChromaDB runs locally with no external services. Falls back to keyword-based retrieval if ChromaDB fails.

4. **Compact JSON** — Survey data uses `separators=(",",":")` to reduce file size from ~45MB to ~28MB while maintaining full fidelity.

5. **Month-over-month variation** — Survey data is engineered with business-specific sentiment shifts (some improve in June, some decline) to enable meaningful comparison queries.
