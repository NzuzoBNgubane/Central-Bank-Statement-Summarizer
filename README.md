# Central Bank Policy PDF Summarizer

A Python script (`pipeline.py`) that fetches central bank policy PDFs or working papers directly into memory, extracts the text, and runs a two-stage map-reduce summarization pipeline using Hugging Face Transformers (`sshleifer/distilbart-cnn-12-6`).

## What It Does

* **In-Memory PDF Ingestion (`download_and_extract_pdf`):** Downloads the target PDF via `requests` into a `BytesIO` buffer and extracts page-by-page text using `pypdf` without writing temporary PDFs to disk.
* **Paragraph-Aware Chunking (`chunk_text`):** Splits long policy documents along newline boundaries into ~2,500-character blocks to stay within sequence length limits.
* **Map-Reduce Summarization (`summarize_central_bank_policy`):** Generates intermediate summaries for each substantive section (skipping short headers/footers under 100 characters) using greedy decoding (`do_sample=False`), then condenses the combined section summaries into a final 60-to-150-token executive brief.

## Requirements

* Python 3.10+
* `requests`
* `pypdf`
* `transformers`
* `torch` (backend required by Hugging Face Seq2Seq models)

Install dependencies via:

```bash
pip install requests pypdf transformers torch
```

## Usage

Run the script directly to summarize the default Federal Reserve FEDS working paper URL (or swap `sample_pdf_url` in `__main__` for any live central bank PDF link):

```bash
python pipeline.py
```

### Example Output

```text
Downloading policy statement from: https://www.federalreserve.gov/econres/feds/files/2026074pap.pdf
Extracted 42 pages (118430 characters).
Loading Hugging Face model and tokenizer (sshleifer/distilbart-cnn-12-6)...
Split document into 49 sections for summarization...
Generating final macroeconomic policy brief...
==================================================
MACROECONOMIC POLICY EXECUTIVE SUMMARY
==================================================
<Generated 60-150 token summary text>
```

## Assumptions & Limitations

* **General News Pretraining:** Uses `distilbart-cnn-12-6` (trained on CNN/DailyMail news articles) rather than a central-bank-fine-tuned model, so domain-specific monetary policy nuance or econometric notation may be compressed unevenly.
* **Token Truncation on Reduce Step:** If a document has many chunks, concatenating all intermediate summaries can exceed the 1,024-token input cap in the final reduce pass, truncating later sections of very long papers.
* **Text-Extractable PDFs Only:** Relies on embedded PDF text via `pypdf`; scanned image-only documents or multi-column tables may extract poorly without OCR or layout parsing.
