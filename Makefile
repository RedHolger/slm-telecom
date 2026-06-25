.PHONY: help install download process train-sft train-grpo evaluate serve clean

# Default target
help:
	@echo "Available commands:"
	@echo "  install        - Install dependencies"
	@echo "  download       - Download training data"
	@echo "  process        - Process raw data"
	@echo "  train-sft      - Run SFT training"
	@echo "  train-grpo     - Run GRPO training"
	@echo "  evaluate       - Run evaluation"
	@echo "  serve          - Start vLLM server"
	@echo "  test           - Run tests"
	@echo "  lint           - Run linter"
	@echo "  format         - Format code"
	@echo "  clean          - Clean generated files"

# Install dependencies
install:
	pip install -r requirements.txt
	pip install -e .

# Data collection
download:
	python scripts/download_data.py --source all

process:
	python scripts/prepare_dataset.py --input data/raw --output data/processed

# Training
train-sft:
	python scripts/train_sft.py --config configs/sft_config.yaml

train-grpo:
	python scripts/train_grpo.py --config configs/grpo_config.yaml

# Evaluation
evaluate:
	python scripts/evaluate.py --model models/finetuned/qwen3-32b-grpo

# Inference
serve:
	vllm serve models/finetuned/qwen3-32b-grpo \
		--host 0.0.0.0 \
		--port 8000 \
		--tensor-parallel-size 2 \
		--max-model-len 4096

# Development
test:
	python -m pytest tests/ -v

lint:
	ruff check src/
	ruff format src/

format:
	black src/
	ruff format src/

# Cleanup
clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache
	rm -rf wandb
	rm -rf outputs
