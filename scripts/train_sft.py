#!/usr/bin/env python3
"""Supervised Fine-Tuning (SFT) training script."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

from src.utils.config import load_config
from src.utils.logging import setup_logging

logger = setup_logging()

SYS_PROMPT = "You are a telecom troubleshooting expert."


def load_sft_dataset(file_path):
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line.strip())
            text = "system:" + SYS_PROMPT + " user:" + item.get("instruction", "") + " " + item.get("input", "") + " assistant:" + item.get("output", "")
            data.append({"text": text})
    return Dataset.from_list(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="./configs/sft_config.yaml")
    parser.add_argument("--dataset", default="./data/processed/sft_dataset.jsonl")
    parser.add_argument("--output-dir", default="./models/finetuned/qwen3-32b-sft")
    args = parser.parse_args()

    config = load_config(args.config)

    dataset = load_sft_dataset(args.dataset)
    split = dataset.train_test_split(test_size=0.1)
    train_dataset = split["train"]
    eval_dataset = split["test"]

    model = AutoModelForCausalLM.from_pretrained(
        config.model.name,
        torch_dtype=getattr(torch, config.model.torch_dtype),
        device_map=config.model.device_map,
        attn_implementation=config.model.attn_implementation,
    )

    tokenizer = AutoTokenizer.from_pretrained(config.model.name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    lora_config = LoraConfig(
        r=64,
        lora_alpha=128,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    training_args = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=config.training.num_train_epochs,
        per_device_train_batch_size=config.training.per_device_train_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        learning_rate=config.training.learning_rate,
        warmup_ratio=config.training.warmup_ratio,
        logging_steps=config.training.logging_steps,
        save_steps=config.training.save_steps,
        evaluation_strategy=config.training.evaluation_strategy,
        eval_steps=config.training.eval_steps,
        bf16=True,
        tf32=True,
        max_seq_length=config.model.max_seq_length,
        packing=True,
        report_to="wandb",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        peft_config=lora_config,
    )

    logger.info("Starting SFT training...")
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    logger.info(f"SFT training complete. Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
