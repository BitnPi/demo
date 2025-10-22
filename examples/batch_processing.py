#!/usr/bin/env python3
"""
Batch processing example for DeepSeek OCR.
Process multiple images from a directory.
"""

import sys
import os
from pathlib import Path
import argparse

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepseek_ocr_demo import DeepSeekOCR


def process_directory(input_dir, output_dir, task="markdown", extensions=None):
    """
    Process all images in a directory.

    Args:
        input_dir: Input directory containing images
        output_dir: Output directory for results
        task: OCR task type
        extensions: List of file extensions to process
    """
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Find all image files
    input_path = Path(input_dir)
    image_files = []
    for ext in extensions:
        image_files.extend(input_path.glob(f"*{ext}"))
        image_files.extend(input_path.glob(f"*{ext.upper()}"))

    if not image_files:
        print(f"No image files found in {input_dir}")
        return

    print(f"Found {len(image_files)} images to process")

    # Initialize OCR
    ocr = DeepSeekOCR()

    # Process each image
    for i, image_file in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] Processing: {image_file.name}")

        try:
            # Process image
            result = ocr.process_image(str(image_file), task=task)

            # Save result
            output_file = Path(output_dir) / f"{image_file.stem}.txt"
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(result)

            print(f"  Saved to: {output_file}")

        except Exception as e:
            print(f"  Error processing {image_file.name}: {e}")

    print(f"\nProcessing complete! Results saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Batch process images with DeepSeek OCR"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input directory containing images"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory for results"
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=["markdown", "ocr"],
        default="markdown",
        help="OCR task type"
    )

    args = parser.parse_args()

    process_directory(args.input, args.output, args.task)


if __name__ == "__main__":
    main()
