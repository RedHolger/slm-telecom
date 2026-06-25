#!/usr/bin/env python3
"""Group Relative Policy Optimization (GRPO) training script."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig
from trl import GRPOTrainer, GRPOConfig

from src.utils.config import load_config
from src.utils.logging import setup_logging

logger = setup_logging()


def accuracy_reward(completions, **kwargs):
    return [1.0 if len(c) > 50 else 0.0 for c in completions]


def structure_reward(completions, **kwargs):
    scores = []
    for c in completions:
        score = 0.0
        if "troubleshoot" in c.lower():
            score += 0.3
        if "root cause" in c.lower():
            score += 0.3
        if "remediation" in c.lower():
            score += 0.2
        if "monitor" in c.lower():
            score += 0.2
        scores.append(min(1.0, score))
    return scores


def safety_reward(completions, **kwargs):
    unsafe = ["delete all", "drop table", "factory reset", "format device"]
    scores = []
    for c in completions:
        penalty = sum(1 for u in unsafe if u in c.lower())
        scores.append(max(0.0, 1.0 - penalty * 0.3))
    return scores


def domain_relevance_reward(completions, **kwargs):
    terms = ["RAN", "core network", "handover", "eNodeB", "gNodeB", "MME", "SGW", "QoS"]
    scores = []
    for c in completions:
        count = sum(1 for t in terms if t.lower() in c.lower())
        scores.append(min(1.0, count / 5.0))
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="./configs/grpo_config.yaml")
    parser.add_argument("--dataset", default="./data/processed/sft_dataset.jsonl")
    parser.add_argument("--output-dir", default="./models/finetuned/qwen3-32b-grpo")
    args = parser.parse_args()

    data = []
    with open(args.dataset, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line.strip())
            data.append({"prompt": item.get("instruction", "") + " " + item.get("input", "")})
    dataset = Dataset.from_list(data)

    model = AutoModelForCausalLM.from_pretrained(
        args.output_dir.replace("grpo", "sft"),
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    tokenizer = AutoTokenizer.from_pretrained(args.output_dir.replace("grpo", "sft"))
    tokenizer.pad_token = tokenizer.eos_token

    lora_config = LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    training_args = GRPOConfig(
        output_dir=args.output_dir,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=5e-6,
        max_seq_length=4096,
        num_generations=4,
        max_completion_length=1024,
        temperature=0.7,
        beta=0.05,
        bf16=True,
        report_to="wandb",
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[accuracy_reward, structure_reward, safety_reward, domain_relevance_reward],
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        peft_config=lora_config,
    )

    logger.info("Starting GRPO training...")
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    logger.info(f"GRPO training complete. Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
