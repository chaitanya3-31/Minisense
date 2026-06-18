"""
FastAPI application for MiniSense — A Survey Analysis Agent.

Provides a REST API endpoint for submitting business questions
and receiving AI-generated narrative answers backed by survey data
and product FAQ context.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from minisense import config
from minisense.agents.orchestrator import OrchestratorAgent
from minisense.models.schemas import FinalResponse, QueryRequest, QueryResponse
from minisense.rag.pipeline import RAGPipeline


# ---------------------------------------------------------------------------
# Application state
# ---------------------------------------------------------------------------
_orchestrator: OrchestratorAgent | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the orchestrator and RAG pipeline on startup."""
    global _orchestrator

    # Initialize RAG pipeline and ingest FAQ
    rag_pipeline = RAGPipeline()
    rag_pipeline.ingest()
    print(f"[MiniSense] RAG pipeline initialized: {len(rag_pipeline.chunks)} chunks ingested")

    # Initialize orchestrator with pre-built RAG pipeline
    _orchestrator = OrchestratorAgent(rag_pipeline=rag_pipeline)
    print("[MiniSense] Orchestrator agent ready")

    yield

    # Cleanup
    _orchestrator = None
    print("[MiniSense] Shutdown complete")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="MiniSense — Survey Analysis Agent",
    description=(
        "AI-powered survey analysis system using multi-agent architecture "
        "and document-grounded RAG to answer business questions about "
        "customer feedback."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static and training assets for UI access
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import json
from pathlib import Path

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_TRAINING_DIR = Path(__file__).resolve().parent.parent / "training"

app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")
app.mount("/training", StaticFiles(directory=str(_TRAINING_DIR)), name="training")


# ---------------------------------------------------------------------------
# API endpoints
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    """Serve the dashboard UI at the root path."""
    return FileResponse(str(_STATIC_DIR / "index.html"))


@app.get("/api/evaluation")
async def get_evaluation_report() -> Dict[str, Any]:
    """Retrieve the RAG pipeline evaluation report JSON."""
    report_path = config.DATA_DIR / "rag_evaluation_report.json"
    if not report_path.exists():
        # Fallback to run evaluation dynamically if missing
        from minisense.evaluation.rag_evaluation import evaluate_rag_pipeline
        try:
            report = evaluate_rag_pipeline()
            with open(report_path, "w") as f:
                json.dump(report, f, indent=2, default=str)
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Evaluation report not found and could not be run: {str(e)}"
            )
    
    try:
        with open(report_path, "r") as f:
            return json.load(f)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error reading evaluation report: {str(e)}"
        )


@app.get("/health")
async def health_check() -> Dict[str, str]:
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "MiniSense",
        "model": config.LLM_MODEL,
    }


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """Submit a business question about survey data.

    The orchestrator will:
    1. Decompose the question into sub-tasks
    2. Route to DataAgent, RAGAgent, ComparisonAgent as needed
    3. Synthesize a coherent narrative answer

    Args:
        request: QueryRequest with the business question.

    Returns:
        QueryResponse with the narrative answer and supporting data.
    """
    if _orchestrator is None:
        raise HTTPException(
            status_code=503,
            detail="Service not ready. Orchestrator not initialized.",
        )

    start_time = time.time()

    try:
        result: FinalResponse = await _orchestrator.answer(request.question)

        elapsed = round(time.time() - start_time, 2)
        print(f"[MiniSense] Query processed in {elapsed}s: {request.question[:80]}...")

        return QueryResponse(
            question=result.question,
            answer=result.answer,
            supporting_data=result.supporting_data,
            sources=result.sources,
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}",
        )


@app.post("/query/detailed", response_model=FinalResponse)
async def query_detailed(request: QueryRequest) -> FinalResponse:
    """Submit a question and get the full detailed response including
    execution plan and all agent results.

    Args:
        request: QueryRequest with the business question.

    Returns:
        Full FinalResponse with all sub-agent outputs.
    """
    if _orchestrator is None:
        raise HTTPException(
            status_code=503,
            detail="Service not ready.",
        )

    try:
        return await _orchestrator.answer(request.question)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}",
        )


@app.post("/api/classify")
async def classify_feedback_proxy(request: dict) -> dict:
    """Proxy classification request to the fine-tuned model server on port 8001."""
    import httpx
    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                "http://localhost:8001/classify",
                json=request,
                timeout=15.0
            )
            if response.status_code == 200:
                res_data = response.json()
                res_data["fallback"] = False
                return res_data
            else:
                from minisense.training.serve_lora import _mock_classify
                category = _mock_classify(request.get("text", ""))
                return {"text": request.get("text", ""), "category": category, "confidence": 0.90, "fallback": True}
        except Exception:
            try:
                from minisense.training.serve_lora import _mock_classify
                category = _mock_classify(request.get("text", ""))
                return {"text": request.get("text", ""), "category": category, "confidence": 0.90, "fallback": True}
            except Exception as e:
                raise HTTPException(
                    status_code=500,
                    detail=f"Classification server down and mock fallback failed: {str(e)}"
                )

