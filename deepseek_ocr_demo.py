#!/usr/bin/env python3
"""
DeepSeek OCR Demo
A demonstration of DeepSeek-OCR model for document conversion and OCR tasks.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from PIL import Image
import argparse
import os


class DeepSeekOCR:
    """
    DeepSeek OCR model wrapper for easy inference.
    """

    def __init__(self, model_name="deepseek-ai/DeepSeek-OCR", device=None):
        """
        Initialize DeepSeek OCR model.

        Args:
            model_name: Model name or path
            device: Device to use (cuda/cpu). Auto-detected if None.
        """
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading DeepSeek OCR model on {self.device}...")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )

        # Load model
        model_kwargs = {
            "torch_dtype": torch.bfloat16 if self.device == "cuda" else torch.float32,
            "trust_remote_code": True,
        }

        # Use flash attention if available on CUDA
        if self.device == "cuda":
            try:
                model_kwargs["attn_implementation"] = "flash_attention_2"
            except Exception as e:
                print(f"Flash attention not available: {e}")
                print("Using standard attention instead.")

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **model_kwargs
        ).to(self.device)

        self.model.eval()
        print("Model loaded successfully!")

    def process_image(self, image_path, task="markdown", max_new_tokens=2048):
        """
        Process an image with DeepSeek OCR.

        Args:
            image_path: Path to the image file
            task: Type of processing ("markdown" or "ocr")
            max_new_tokens: Maximum number of tokens to generate

        Returns:
            Extracted text/markdown from the image
        """
        # Load image
        image = Image.open(image_path).convert("RGB")

        # Prepare prompt based on task
        if task == "markdown":
            prompt = "<image>\n<|grounding|>Convert the document to markdown."
        else:  # ocr
            prompt = "<image>\n<|grounding|>OCR this image."

        # Prepare inputs
        inputs = self.tokenizer(
            prompt,
            images=[image],
            return_tensors="pt"
        ).to(self.device)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )

        # Decode output
        result = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract only the generated part (after the prompt)
        if "<|grounding|>" in result:
            result = result.split("<|grounding|>")[-1].strip()

        return result

    def batch_process(self, image_paths, task="markdown", max_new_tokens=2048):
        """
        Process multiple images in batch.

        Args:
            image_paths: List of image file paths
            task: Type of processing ("markdown" or "ocr")
            max_new_tokens: Maximum number of tokens to generate

        Returns:
            List of extracted texts/markdown
        """
        results = []
        for i, image_path in enumerate(image_paths):
            print(f"Processing image {i+1}/{len(image_paths)}: {image_path}")
            result = self.process_image(image_path, task, max_new_tokens)
            results.append(result)
        return results


def main():
    parser = argparse.ArgumentParser(description="DeepSeek OCR Demo")
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to the image file"
    )
    parser.add_argument(
        "--task",
        type=str,
        choices=["markdown", "ocr"],
        default="markdown",
        help="Task type: 'markdown' for document conversion or 'ocr' for general OCR"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Output file path (optional)"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Maximum number of tokens to generate"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="deepseek-ai/DeepSeek-OCR",
        help="Model name or path"
    )

    args = parser.parse_args()

    # Check if image exists
    if not os.path.exists(args.image):
        print(f"Error: Image file not found: {args.image}")
        return

    # Initialize model
    ocr = DeepSeekOCR(model_name=args.model)

    # Process image
    print(f"\nProcessing image: {args.image}")
    print(f"Task: {args.task}")
    result = ocr.process_image(args.image, task=args.task, max_new_tokens=args.max_tokens)

    # Display result
    print("\n" + "="*80)
    print("RESULT:")
    print("="*80)
    print(result)
    print("="*80)

    # Save to file if requested
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(result)
        print(f"\nResult saved to: {args.output}")


if __name__ == "__main__":
    main()
