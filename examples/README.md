# DeepSeek OCR Examples

This directory contains example scripts demonstrating various use cases for DeepSeek OCR.

## Examples

### 1. Basic Usage (`basic_usage.py`)

Introduction to the basic API and common use cases.

```bash
python examples/basic_usage.py
```

Shows:
- Initializing the model
- Document to Markdown conversion
- General OCR
- Batch processing

### 2. Batch Processing (`batch_processing.py`)

Process multiple images from a directory.

```bash
python examples/batch_processing.py \
    --input /path/to/images \
    --output /path/to/results \
    --task markdown
```

Features:
- Automatic directory scanning
- Batch processing with progress tracking
- Automatic output organization
- Error handling for individual files

### 3. Advanced Usage (`advanced_usage.py`)

Advanced features and custom prompts.

```bash
python examples/advanced_usage.py
```

Demonstrates:
- Custom prompt engineering
- Table extraction
- Structured data extraction
- Multilingual OCR
- Targeted information extraction

## Running the Examples

1. Make sure you've installed all dependencies:
   ```bash
   pip install -r ../requirements.txt
   ```

2. Run any example script:
   ```bash
   python examples/basic_usage.py
   ```

3. For scripts that require image input, prepare some test images first.

## Creating Your Own Examples

You can use these examples as templates for your own use cases:

```python
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepseek_ocr_demo import DeepSeekOCR

# Your code here
ocr = DeepSeekOCR()
result = ocr.process_image("your_image.jpg", task="markdown")
print(result)
```

## Common Use Cases

### Document Digitization
Convert scanned documents to editable Markdown format while preserving structure.

### Receipt Processing
Extract text and structured data from receipts and invoices.

### Form Processing
Parse forms and extract field values automatically.

### Table Extraction
Convert tables in images to markdown or structured formats.

### Screenshot OCR
Extract text from screenshots for documentation or analysis.

### Multi-page Documents
Process multiple pages in batch and combine results.

## Tips

1. **Image Quality**: Higher quality images produce better results
2. **Preprocessing**: Consider basic image preprocessing (contrast adjustment, noise reduction) for difficult images
3. **Prompt Engineering**: Experiment with different prompts for better structured output
4. **Batch Size**: Process images in batches to optimize GPU utilization
5. **Memory Management**: For large batches, process in smaller chunks to avoid memory issues
