#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "trl>=0.12.0",
#     "peft>=0.7.0",
#     "transformers>=4.51.0",
#     "accelerate>=0.24.0",
#     "datasets>=2.18.0",
#     "trackio",
# ]
# ///

"""
Evaluate an SFT LoRA adapter on a held-out dataset slice.

This script reports:
- eval_loss
- perplexity (exp(eval_loss))

Usage with hf_jobs MCP tool:
    hf_jobs("uv", {
        "script": '''<paste this entire file>''',
        "flavor": "t4-small",
        "timeout": "45m",
        "secrets": {"HF_TOKEN": "$HF_TOKEN"},
    })
"""

import math

import trackio
from datasets import load_dataset
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

ADAPTER_MODEL = "username/qwen-sft-adapter"
DATASET_NAME = "open-r1/codeforces-cots"
DATASET_CONFIG = "solutions_decontaminated"
PROJECT_NAME = "qwen-sft"
RUN_NAME = "qwen-sft-eval"
SPACE_ID = "username/trackio"
SEED = 42

# Adjust these to match your training subset strategy.
TRAIN_MAX_SAMPLES = 10_000
EVAL_SAMPLES = 1_000


def format_example(example, tokenizer):
    return tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=True,
    )


def main():
    trackio.init(
        project=PROJECT_NAME,
        name=RUN_NAME,  # trackio.init uses `name`
        space_id=SPACE_ID,
        config={
            "adapter_model": ADAPTER_MODEL,
            "dataset": f"{DATASET_NAME}:{DATASET_CONFIG}",
            "eval_samples": EVAL_SAMPLES,
            "max_length": 1024,
        },
    )

    peft_config = PeftConfig.from_pretrained(ADAPTER_MODEL)
    base_model = AutoModelForCausalLM.from_pretrained(
        peft_config.base_model_name_or_path,
        torch_dtype="auto",
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_MODEL)

    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_MODEL, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG, split="train")
    dataset = dataset.shuffle(seed=SEED)

    start = TRAIN_MAX_SAMPLES
    end = min(start + EVAL_SAMPLES, len(dataset))
    if end <= start:
        raise ValueError(
            "Held-out slice is empty. Reduce TRAIN_MAX_SAMPLES or EVAL_SAMPLES."
        )
    eval_dataset = dataset.select(range(start, end))

    config = SFTConfig(
        output_dir="sft-eval",
        per_device_eval_batch_size=1,
        max_length=1024,
        report_to="trackio",
        project=PROJECT_NAME,
        run_name=RUN_NAME,
    )

    # SFTTrainer expects a train_dataset during initialization.
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=eval_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        formatting_func=lambda ex: format_example(ex, tokenizer),
    )

    metrics = trainer.evaluate()
    eval_loss = metrics.get("eval_loss")
    if eval_loss is not None:
        metrics["perplexity"] = math.exp(eval_loss)
    print(metrics)

    trackio.finish()


if __name__ == "__main__":
    main()
