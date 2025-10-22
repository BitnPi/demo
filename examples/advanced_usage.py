#!/usr/bin/env python3
"""
Advanced usage example for DeepSeek OCR.
Demonstrates custom prompts and advanced features.
"""

import sys
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from PIL import Image

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class AdvancedDeepSeekOCR:
    """
    Advanced wrapper with custom prompt support.
    """

    def __init__(self, model_name="deepseek-ai/DeepSeek-OCR"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading model on {self.device}...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )

        model_kwargs = {
            "torch_dtype": torch.bfloat16 if self.device == "cuda" else torch.float32,
            "trust_remote_code": True,
        }

        if self.device == "cuda":
            try:
                model_kwargs["attn_implementation"] = "flash_attention_2"
            except Exception:
                pass

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **model_kwargs
        ).to(self.device)

        self.model.eval()
        print("Model loaded!")

    def custom_prompt(self, image_path, prompt_text, max_new_tokens=2048):
        """
        Process image with a custom prompt.

        Args:
            image_path: Path to image
            prompt_text: Custom instruction for OCR
            max_new_tokens: Max tokens to generate

        Returns:
            Generated text
        """
        image = Image.open(image_path).convert("RGB")

        # Format: <image>\n<|grounding|>{your custom instruction}
        prompt = f"<image>\n<|grounding|>{prompt_text}"

        inputs = self.tokenizer(
            prompt,
            images=[image],
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )

        result = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        if "<|grounding|>" in result:
            result = result.split("<|grounding|>")[-1].strip()

        return result


def example_table_extraction():
    """Example: Extract tables from documents."""
    print("\nExample 1: Table Extraction")
    print("-" * 80)

    ocr = AdvancedDeepSeekOCR()

    # Custom prompt for table extraction
    prompt = "Extract all tables from this document and format them as markdown tables."

    print(f"Custom prompt: {prompt}")
    print("\nUsage:")
    print("""
    result = ocr.custom_prompt(
        "document_with_table.jpg",
        "Extract all tables from this document and format them as markdown tables."
    )
    """)


def example_structured_extraction():
    """Example: Extract specific structured data."""
    print("\nExample 2: Structured Data Extraction")
    print("-" * 80)

    ocr = AdvancedDeepSeekOCR()

    # Extract specific fields
    prompts = [
        "Extract only the invoice number, date, and total amount from this invoice.",
        "List all names and email addresses found in this document.",
        "Extract the title, author, and publication date from this article."
    ]

    print("Custom prompts for structured extraction:")
    for i, prompt in enumerate(prompts, 1):
        print(f"\n{i}. {prompt}")


def example_multilingual():
    """Example: Multilingual OCR."""
    print("\nExample 3: Multilingual OCR")
    print("-" * 80)

    print("DeepSeek OCR supports multiple languages:")
    print("""
    # Process document in different languages
    result_chinese = ocr.custom_prompt(
        "chinese_document.jpg",
        "OCR this Chinese document."
    )

    result_mixed = ocr.custom_prompt(
        "multilingual.jpg",
        "OCR this document and preserve the original language for each section."
    )
    """)


def example_specific_regions():
    """Example: Focus on specific regions."""
    print("\nExample 4: Targeted Extraction")
    print("-" * 80)

    print("Extract specific information:")
    print("""
    # Extract only headers
    headers = ocr.custom_prompt(
        "document.jpg",
        "Extract only the section headers from this document."
    )

    # Extract footnotes
    footnotes = ocr.custom_prompt(
        "document.jpg",
        "Extract only the footnotes and references from this document."
    )

    # Extract highlighted text
    highlights = ocr.custom_prompt(
        "annotated_doc.jpg",
        "Extract only the highlighted or underlined text from this document."
    )
    """)


def main():
    """Run advanced examples."""
    print("DeepSeek OCR - Advanced Usage Examples")
    print("=" * 80)

    print("\nThese examples demonstrate advanced features using custom prompts.")
    print("The model can be instructed to extract specific information,")
    print("format output in particular ways, or focus on certain elements.\n")

    example_table_extraction()
    example_structured_extraction()
    example_multilingual()
    example_specific_regions()

    print("\n" + "=" * 80)
    print("\nKey Points:")
    print("- Use custom prompts with the format: '<image>\\n<|grounding|>{instruction}'")
    print("- Be specific about what you want to extract")
    print("- The model understands context and can follow complex instructions")
    print("- Works with multiple languages and mixed-language documents")


if __name__ == "__main__":
    main()
