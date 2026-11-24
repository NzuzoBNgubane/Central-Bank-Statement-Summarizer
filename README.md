# pipeline.py

Script for pulling central bank policy PDFs or working papers into memory, extracting the text, and running a two-stage map-reduce summarization pipeline with `sshleifer/distilbart-cnn-12-6`.

## How it works

* `download_and_extract_pdf` — Downloads the target PDF via `requests` into a `BytesIO` buffer and extracts text page-by-page using `pypdf` (no temp files written to disk).
* `chunk_text` — Splits long documents along newline boundaries into ~2,500-character blocks to fit within model context limits.
* `summarize_central_bank_policy` — Summarizes each substantive chunk (>100 characters) using greedy decoding (`do_sample=False`), then runs a second pass over the combined summaries to produce a 60–150 token brief.

## Setup & Usage

Requires Python 3.10+ along with `requests`, `pypdf`, `transformers`, and `torch`:

```bash
pip install requests pypdf transformers torch
python pipeline.py
```

By default, running `pipeline.py` fetches a Federal Reserve FEDS working paper (change `sample_pdf_url` in `__main__` to point to another PDF):

```text
Downloading policy statement from: https://www.federalreserve.gov/econres/feds/files/2026074pap.pdf
Extracted 42 pages (118430 characters).
Loading Hugging Face model and tokenizer (sshleifer/distilbart-cnn-12-6)...
Split document into 49 sections for summarization...
Generating final macroeconomic policy brief...
==================================================
MACROECONOMIC POLICY EXECUTIVE SUMMARY
==================================================
...
```

