#!/usr/bin/env python3
"""Prepare training datasets from raw documents."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_collection.parser import DocumentParser, TroubleshootingExtractor
from src.data_collection.preprocessor import DocumentPreprocessor, SyntheticDataGenerator
from src.utils.logging import setup_logging

logger = setup_logging()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="./data/raw")
    parser.add_argument("--output", default="./data/processed")
    parser.add_argument("--synthetic", type=int, default=0, help="Generate N synthetic examples")
    args = parser.parse_args()

    raw_dir = Path(args.input)
    processed_dir = Path(args.output)
    processed_dir.mkdir(parents=True, exist_ok=True)

    doc_parser = DocumentParser()
    extractor = TroubleshootingExtractor()
    preprocessor = DocumentPreprocessor()

    all_examples = []

    # Process downloaded documents
    for doc_file in raw_dir.rglob("*.*"):
        if doc_file.suffix.lower() in [".pdf", ".html", ".htm", ".txt"]:
            try:
                parsed = doc_parser.parse_document(doc_file)
                if parsed:
                    sections = extractor.extract_troubleshooting_sections(parsed)
                    for section in sections:
                        examples = preprocessor.preprocess_document(
                            {"sections": [section], "file_name": doc_file.name}
                        )
                        all_examples.extend(examples)
            except Exception as e:
                logger.error(f"Failed to process {doc_file}: {e}")

    # Generate synthetic examples if requested
    if args.synthetic > 0:
        generator = SyntheticDataGenerator()
        synthetic = generator.generate_examples(args.synthetic)
        all_examples.extend(synthetic)
        logger.info(f"Generated {len(synthetic)} synthetic examples")

    # Save datasets
    if all_examples:
        sft_path = processed_dir / "sft_dataset.jsonl"
        preprocessor.save_training_dataset(all_examples, str(sft_path))

        # Create evaluation split
        eval_size = max(1, len(all_examples) // 10)
        eval_examples = all_examples[:eval_size]
        eval_path = processed_dir.parent / "evaluation" / "scenarios.jsonl"
        preprocessor.save_training_dataset(eval_examples, str(eval_path))

        logger.info(f"Total examples: {len(all_examples)}")
        logger.info(f"Training: {len(all_examples) - eval_size}")
        logger.info(f"Evaluation: {eval_size}")
    else:
        logger.warning("No examples extracted. Generate synthetic data with --synthetic N")


if __name__ == "__main__":
    main()
