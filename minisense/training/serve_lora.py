#!/usr/bin/env python3
"""
Model Serving Script: Serving QLoRA Adapters alongside the base LLM.

Demonstrates how to load a fine-tuned LoRA adapter with PEFT and expose it
as a FastAPI classification endpoint.

For production high-throughput serving, use vLLM:
  vllm serve Qwen/Qwen2.5-0.5B-Instruct \
      --enable-lora \
      --lora-modules survey-classifier=/path/to/adapter

Dependencies:
  pip install torch transformers peft fastapi uvicorn

Run:
  python -m minisense.training.serve_lora --port 8001
"""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ── Classification schema ───────────────────────────────────────────────────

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


class ClassificationRequest(BaseModel):
    text: str = Field(..., description="Survey feedback free-text to classify")


class ClassificationResponse(BaseModel):
    text: str
    category: str
    confidence: float = 1.0


# ── Model state ─────────────────────────────────────────────────────────────

_model = None
_tokenizer = None
_use_mock: bool = False  # True when GPU/model is unavailable


def _load_model(
    base_model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    adapter_path: str = None,
) -> None:
    """Load base model + LoRA adapter. Falls back to mock on failure or if no GPU/RAM is sufficient."""
    global _model, _tokenizer, _use_mock

    if adapter_path is None:
        adapter_path = str(
            Path(__file__).resolve().parent.parent
            / "models"
            / "adapters"
            / "survey_classifier"
        )

    # Try to load base model name from adapter config
    config_path = Path(adapter_path) / "adapter_config.json"
    if config_path.exists():
        try:
            import json
            with open(config_path) as f:
                cfg = json.load(f)
                base_model_name = cfg.get("base_model_name_or_path", base_model_name)
                print(f"Detected base model from adapter config: {base_model_name}")
        except Exception as e:
            print(f"[WARN] Could not parse adapter config: {e}")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        use_cuda = torch.cuda.is_available()

        print(f"Loading tokenizer from: {adapter_path} or fallback to {base_model_name}")
        try:
            _tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
        except Exception:
            _tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
        _tokenizer.pad_token = _tokenizer.eos_token
        if getattr(_tokenizer, "chat_template", None) is None:
            print("  Tokenizer has no chat template. Assigning default ChatML template …")
            _tokenizer.chat_template = "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}{% endfor %}"


        # Configure loading args based on hardware
        if use_cuda:
            print(f"Loading base model (8-bit): {base_model_name}")
            base = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                load_in_8bit=True,
                device_map="auto",
                torch_dtype=torch.float16,
                trust_remote_code=True,
            )
        else:
            print(f"CUDA not available. Loading base model on CPU: {base_model_name}")
            base = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                device_map="cpu",
                torch_dtype=torch.float32,
                trust_remote_code=True,
            )

        print(f"Loading LoRA adapter from: {adapter_path}")
        _model = PeftModel.from_pretrained(base, adapter_path)
        _model.eval()
        print("✓ Model and adapter loaded successfully.")

    except Exception as e:
        print(f"[WARN] Could not load model/adapter ({e}). Using keyword-based mock.")
        _use_mock = True


def _mock_classify(text: str) -> str:
    """Keyword-based fallback classifier for offline / CPU testing."""
    t = text.lower()
    # Topic detection
    if any(w in t for w in ("food", "meal", "dish", "taste", "delicious", "bland")):
        topic = "Food Quality"
    elif any(w in t for w in ("wait", "slow", "queue", "fast", "quick")):
        topic = "Wait Time"
    elif any(w in t for w in ("clean", "dirty", "hygiene", "restroom", "filthy")):
        topic = "Cleanliness"
    else:
        topic = "Staff & Service"
    # Sentiment detection
    neg = ("terrible", "worst", "awful", "horrible", "rude", "bad", "poor",
           "disgusting", "never", "waste", "disappointed")
    sentiment = "Negative" if any(w in t for w in neg) else "Positive"
    return f"{sentiment} - {topic}"


# ── FastAPI lifespan ────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model on startup."""
    _load_model()
    yield


app = FastAPI(
    title="MiniSense Fine-Tuned Model Server",
    description="Inference server for classifying survey text via a QLoRA adapter.",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Endpoints ───────────────────────────────────────────────────────────────

@app.post("/classify", response_model=ClassificationResponse)
async def classify_feedback(request: ClassificationRequest):
    """Classify free-text survey response."""
    if _use_mock:
        category = _mock_classify(request.text)
        return ClassificationResponse(
            text=request.text, category=category, confidence=0.90
        )

    if _model is None or _tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    import torch

    # Format the prompt using chat template if available, fallback otherwise
    try:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Feedback: {request.text}"}
        ]
        prompt = _tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        prompt = f"<s>[INST] {SYSTEM_PROMPT}\n\nFeedback: {request.text} [/INST]"

    inputs = _tokenizer(prompt, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = inputs.to("cuda")

    with torch.no_grad():
        outputs = _model.generate(
            **inputs, max_new_tokens=20, temperature=0.1, do_sample=False
        )

    input_len = inputs.input_ids.shape[1]
    generated = _tokenizer.decode(
        outputs[0][input_len:], skip_special_tokens=True
    ).strip()

    # Match output to closest valid category
    matched = "Positive - Staff & Service"
    for cat in CATEGORIES:
        if cat.lower() in generated.lower():
            matched = cat
            break

    return ClassificationResponse(
        text=request.text, category=matched, confidence=0.98
    )


@app.get("/health")
async def health():
    try:
        import torch
        has_cuda = torch.cuda.is_available()
    except ImportError:
        has_cuda = False
    return {
        "status": "healthy",
        "mode": "mock" if _use_mock else ("gpu" if has_cuda else "cpu"),
    }



# ── CLI entry point ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve the fine-tuned adapter.")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=args.port)
