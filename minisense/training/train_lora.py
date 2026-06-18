#!/usr/bin/env python3
"""
Fine-Tuning Script: QLoRA/LoRA SFT on Mistral-7B / Llama-8B / Qwen-0.5B.

Demonstrates a production-ready fine-tuning pipeline using:
  - PEFT (QLoRA 4-bit adapters on GPU, standard LoRA on CPU)
  - TRL (SFTTrainer)

Run:
  python -m minisense.training.train_lora \
      --base_model Qwen/Qwen2.5-0.5B-Instruct \
      --max_samples 100 \
      --epochs 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _check_deps() -> bool:
    """Verify that required dependencies are available."""
    missing = []
    for mod in ("torch", "transformers", "peft", "trl", "datasets", "accelerate"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if missing:
        print(
            f"ERROR: The following packages are not installed: {', '.join(missing)}\n"
            "Install them with:\n"
            "  pip install torch transformers peft trl datasets accelerate\n"
        )
        return False
    return True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fine-tune an LLM on survey feedback categories."
    )
    p.add_argument(
        "--base_model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="HuggingFace model ID or local path (e.g., Qwen/Qwen2.5-0.5B-Instruct or mistralai/Mistral-7B-Instruct-v0.3)",
    )
    p.add_argument(
        "--data_dir",
        default=str(Path(__file__).resolve().parent.parent / "data" / "fine_tuning"),
        help="Directory containing train.jsonl and val.jsonl",
    )
    p.add_argument(
        "--output_dir",
        default=str(
            Path(__file__).resolve().parent.parent
            / "models"
            / "adapters"
            / "survey_classifier"
        ),
        help="Where to save trained adapter checkpoints",
    )
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--gradient_accumulation", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Limit number of training samples (useful for quick local CPU tests)",
    )
    p.add_argument(
        "--dry_run",
        action="store_true",
        help="Print configuration without starting training",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("  MiniSense Fine-Tuning Pipeline — QLoRA/LoRA Trainer")
    print("=" * 60)
    print(f"  Base model : {args.base_model}")
    print(f"  Data dir   : {args.data_dir}")
    print(f"  Output dir : {args.output_dir}")
    print(f"  Epochs     : {args.epochs}")
    print(f"  Batch size : {args.batch_size} × {args.gradient_accumulation} accum")
    print(f"  LR         : {args.lr}")
    if args.max_samples:
        print(f"  Max samples: {args.max_samples}")
    print()

    # ── Verify data files exist ─────────────────────────────────────────
    data_dir = Path(args.data_dir)
    train_path = data_dir / "train.jsonl"
    val_path = data_dir / "val.jsonl"

    for label, p in [("train", train_path), ("val", val_path)]:
        if not p.exists():
            print(f"ERROR: {label} data not found at {p}")
            print("Run 'python -m minisense.training.curate_dataset' first.")
            sys.exit(1)
        count = sum(1 for _ in open(p))
        print(f"  ✓ {label:5s} → {count:,} examples ({p.name})")

    if args.dry_run:
        print("\n  [DRY RUN] Configuration validated. Exiting.")
        return

    # ── Guard dependencies ──────────────────────────────────────────────
    if not _check_deps():
        sys.exit(1)

    import torch
    from datasets import load_dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainingArguments,
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from trl import SFTTrainer

    # ── 1. Load datasets ────────────────────────────────────────────────
    print("\nLoading datasets …")
    dataset = load_dataset(
        "json",
        data_files={"train": str(train_path), "validation": str(val_path)},
    )
    
    if args.max_samples:
        print(f"Truncating datasets to {args.max_samples} train / {max(10, args.max_samples // 5)} val samples")
        dataset["train"] = dataset["train"].select(range(min(args.max_samples, len(dataset["train"]))))
        dataset["validation"] = dataset["validation"].select(range(min(max(10, args.max_samples // 5), len(dataset["validation"]))))

    print(f"  train      : {len(dataset['train']):,} examples")
    print(f"  validation : {len(dataset['validation']):,} examples")

    # ── 2. Quantization / Hardware configuration ───────────────────────
    use_cuda = torch.cuda.is_available()
    model_kwargs = {"trust_remote_code": True}
    
    if use_cuda:
        print("\nCUDA available. Configuring 4-bit NF4 quantization (QLoRA) …")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["device_map"] = "auto"
    else:
        print("\nCUDA not available. Loading base model on CPU in float32 (LoRA) …")
        model_kwargs["device_map"] = "cpu"
        model_kwargs["torch_dtype"] = torch.float32

    # ── 3. Load tokenizer & model ───────────────────────────────────────
    print(f"\nLoading tokenizer: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model, trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    if getattr(tokenizer, "chat_template", None) is None:
        print("  Tokenizer has no chat template. Assigning default ChatML template …")
        tokenizer.chat_template = "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}{% endfor %}"

    print(f"Loading base model …")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        **model_kwargs,
    )
    
    if use_cuda:
        model = prepare_model_for_kbit_training(model)

    # ── 4. LoRA adapter config ──────────────────────────────────────────
    print("Configuring LoRA adapters …")
    
    # Target modules mapping based on architecture
    target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]
    model_name_lower = args.base_model.lower()
    if "gpt2" in model_name_lower:
        target_modules = ["c_attn"]
    elif "qwen" in model_name_lower:
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=target_modules,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # ── 5. Training arguments & Trainer initialization ───────────────────
    try:
        from trl import SFTConfig
        print("Using SFTConfig for SFTTrainer configuration …")
        training_args = SFTConfig(
            output_dir=args.output_dir,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            logging_steps=5,
            eval_strategy="epoch",
            save_strategy="epoch",
            bf16=use_cuda,
            use_cpu=not use_cuda,
            gradient_checkpointing=use_cuda,
            report_to="none",
            dataset_text_field="messages",
            max_length=256,
        )
        trainer_kwargs = {
            "model": model,  # Raw base model
            "train_dataset": dataset["train"],
            "eval_dataset": dataset["validation"],
            "peft_config": lora_config,
            "processing_class": tokenizer,
            "args": training_args,
        }
    except ImportError:
        print("Falling back to standard TrainingArguments and direct SFTTrainer arguments …")
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        training_args = TrainingArguments(
            output_dir=args.output_dir,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            logging_steps=5,
            eval_strategy="epoch",
            save_strategy="epoch",
            bf16=use_cuda,
            use_cpu=not use_cuda,
            gradient_checkpointing=use_cuda,
            report_to="none",
        )
        trainer_kwargs = {
            "model": model,  # Wrapped PeftModel
            "train_dataset": dataset["train"],
            "eval_dataset": dataset["validation"],
            "peft_config": lora_config,
            "dataset_text_field": "messages",
            "max_seq_length": 256,
            "tokenizer": tokenizer,
            "args": training_args,
        }

    # ── 6. Trainer ──────────────────────────────────────────────────────
    print("\nInitializing SFTTrainer …")
    trainer = SFTTrainer(**trainer_kwargs)

    # ── 7. Train ────────────────────────────────────────────────────────
    print("\nStarting LoRA training run …")
    trainer.train()
    
    # Save the trained adapter and tokenizer
    print(f"\nSaving adapter & tokenizer to: {args.output_dir}")
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    
    print(f"\n✓ Training complete.")


if __name__ == "__main__":
    main()
