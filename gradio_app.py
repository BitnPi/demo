#!/usr/bin/env python3
"""
DeepSeek OCR Gradio Web Interface
Interactive web demo for DeepSeek-OCR model.
"""

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from PIL import Image


class DeepSeekOCRInterface:
    """
    Gradio interface for DeepSeek OCR.
    """

    def __init__(self, model_name="deepseek-ai/DeepSeek-OCR"):
        """Initialize the model."""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading model on {self.device}...")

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
        print("Model loaded successfully!")

    def process(self, image, task_type, max_tokens):
        """
        Process image with DeepSeek OCR.

        Args:
            image: PIL Image
            task_type: "Convert to Markdown" or "General OCR"
            max_tokens: Maximum tokens to generate

        Returns:
            Extracted text
        """
        if image is None:
            return "Please upload an image."

        # Prepare prompt
        if task_type == "Convert to Markdown":
            prompt = "<image>\n<|grounding|>Convert the document to markdown."
        else:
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
                max_new_tokens=int(max_tokens),
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id
            )

        # Decode
        result = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract generated part
        if "<|grounding|>" in result:
            result = result.split("<|grounding|>")[-1].strip()

        return result


def create_demo():
    """Create and return Gradio interface."""
    # Initialize model
    ocr_interface = DeepSeekOCRInterface()

    # Create Gradio interface
    with gr.Blocks(title="DeepSeek OCR Demo") as demo:
        gr.Markdown("""
        # DeepSeek OCR Demo

        Upload an image containing text or a document to extract text using DeepSeek-OCR.

        **Features:**
        - Convert documents to Markdown format
        - General OCR for any text in images
        - Handles complex layouts and tables
        - Compresses text by up to 10x while maintaining 97% accuracy

        **Model:** DeepSeek-OCR (3B parameters)
        """)

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(
                    type="pil",
                    label="Upload Image",
                    height=400
                )

                task_type = gr.Radio(
                    choices=["Convert to Markdown", "General OCR"],
                    value="Convert to Markdown",
                    label="Task Type"
                )

                max_tokens = gr.Slider(
                    minimum=512,
                    maximum=4096,
                    value=2048,
                    step=128,
                    label="Max Tokens"
                )

                submit_btn = gr.Button("Process Image", variant="primary")

            with gr.Column(scale=1):
                output_text = gr.Textbox(
                    label="Extracted Text",
                    lines=20,
                    show_copy_button=True
                )

        # Examples
        gr.Markdown("### Examples")
        gr.Markdown(
            "Try uploading:\n"
            "- Screenshots of documents\n"
            "- Photos of printed text\n"
            "- Tables and forms\n"
            "- Handwritten notes (limited support)\n"
        )

        # Connect components
        submit_btn.click(
            fn=ocr_interface.process,
            inputs=[image_input, task_type, max_tokens],
            outputs=output_text
        )

    return demo


def main():
    """Launch Gradio app."""
    demo = create_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )


if __name__ == "__main__":
    main()
