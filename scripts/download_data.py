#!/usr/bin/env python3
"""
Main script for downloading telecom documents.
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_collection.collector import TelecomDocumentCollector
from src.data_collection.parser import DocumentParser, TroubleshootingExtractor
from src.data_collection.preprocessor import DocumentPreprocessor
from src.utils.logging import setup_logging

logger = setup_logging()


def main():
    parser = argparse.ArgumentParser(
        description="Download and process telecom documents"
    )
    parser.add_argument(
        "--source",
        choices=["3gpp", "tmforum", "all"],
        default="all",
        help="Source to download from"
    )
    parser.add_argument(
        "--series",
        nargs="+",
        default=["23", "36", "38"],
        help="3GPP specification series to download"
    )
    parser.add_argument(
        "--output-dir",
        default="./data/raw",
        help="Output directory for downloaded files"
    )
    parser.add_argument(
        "--processed-dir",
        default="./data/processed",
        help="Output directory for processed data"
    )
    
    args = parser.parse_args()
    
    # Initialize components
    collector = TelecomDocumentCollector(args.output_dir)
    doc_parser = DocumentParser()
    extractor = TroubleshootingExtractor()
    preprocessor = DocumentPreprocessor()
    
    # Download documents
    logger.info(f"Starting download from source: {args.source}")
    
    if args.source in ["3gpp", "all"]:
        logger.info("Downloading 3GPP specifications...")
        collector.download_3gpp_specs(args.series)
    
    if args.source in ["tmforum", "all"]:
        logger.info("Downloading TM Forum documentation...")
        collector.download_tmforum_docs()
    
    # Process downloaded documents
    logger.info("Processing downloaded documents...")
    
    raw_dir = Path(args.output_dir)
    processed_dir = Path(args.output_dir)
    
    all_examples = []
    
    for doc_file in raw_dir.rglob("*.*"):
        if doc_file.suffix.lower() in [".pdf", ".html", ".txt"]:
            try:
                # Parse document
                parsed = doc_parser.parse_document(doc_file)
                
                if parsed:
                    # Extract troubleshooting sections
                    troubleshooting = extractor.extract_troubleshooting_sections(parsed)
                    
                    # Create training examples
                    for section in troubleshooting:
                        examples = preprocessor.preprocess_document(
                            {"sections": [section], "file_name": doc_file.name}
                        )
                        all_examples.extend(examples)
            
            except Exception as e:
                logger.error(f"Failed to process {doc_file}: {e}")
    
    # Save processed dataset
    if all_examples:
        output_path = Path(args.processed_dir) / "sft_dataset.jsonl"
        preprocessor.save_training_dataset(all_examples, str(output_path))
        logger.info(f"Created dataset with {len(all_examples)} examples")
    else:
        logger.warning("No training examples extracted")
    
    logger.info("Download and processing complete!")


if __name__ == "__main__":
    main()
