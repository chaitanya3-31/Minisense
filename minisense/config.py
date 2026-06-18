"""
Central configuration for MiniSense.

Loads settings from environment variables / .env file, providing
sensible defaults for all tunable parameters.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root
_PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(_PROJECT_ROOT / ".env")
load_dotenv(_PROJECT_ROOT.parent / ".env")  # Also check parent dir

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = _PROJECT_ROOT / "data"
SURVEY_DATA_PATH = DATA_DIR / "survey_responses.json"
FAQ_DOCUMENT_PATH = DATA_DIR / "product_faq.txt"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"

# ---------------------------------------------------------------------------
# LLM Configuration
# ---------------------------------------------------------------------------
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "2048"))

# ---------------------------------------------------------------------------
# RAG Configuration
# ---------------------------------------------------------------------------
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "300"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))
TOP_K: int = int(os.getenv("TOP_K", "5"))
CHUNKING_STRATEGY: str = os.getenv("CHUNKING_STRATEGY", "sentence_aware")
# Options: "fixed_size", "sentence_aware", "semantic"

# ---------------------------------------------------------------------------
# Server Configuration
# ---------------------------------------------------------------------------
HOST: str = os.getenv("HOST", "0.0.0.0")
PORT: int = int(os.getenv("PORT", "8000"))
