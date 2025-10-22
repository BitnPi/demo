#!/usr/bin/env python3
"""
Basic usage example for DeepSeek OCR.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepseek_ocr_demo import DeepSeekOCR


def main():
    """Basic usage example."""
    print("DeepSeek OCR - Basic Usage Example")
    print("=" * 80)

    # Initialize the OCR model
    print("\n1. Initializing DeepSeek OCR model...")
    ocr = DeepSeekOCR()

    # Example 1: Convert document to markdown
    print("\n2. Example: Document to Markdown")
    print("-" * 80)
    print("Upload an image of a document and convert it to markdown:")
    print("Replace 'path/to/your/document.jpg' with an actual image path")
    print("\nCode:")
    print("""
    result = ocr.process_image(
        "path/to/your/document.jpg",
        task="markdown"
    )
    print(result)
    """)

    # Example 2: General OCR
    print("\n3. Example: General OCR")
    print("-" * 80)
    print("Extract text from any image:")
    print("\nCode:")
    print("""
    result = ocr.process_image(
        "path/to/your/image.png",
        task="ocr"
    )
    print(result)
    """)

    # Example 3: Batch processing
    print("\n4. Example: Batch Processing")
    print("-" * 80)
    print("Process multiple images at once:")
    print("\nCode:")
    print("""
    image_paths = [
        "image1.jpg",
        "image2.jpg",
        "image3.jpg"
    ]

    results = ocr.batch_process(image_paths, task="markdown")

    for i, result in enumerate(results):
        print(f"\\nResult {i+1}:")
        print(result)
    """)

    print("\n" + "=" * 80)
    print("To run these examples, replace the image paths with your own images.")


if __name__ == "__main__":
    main()
