import os
import requests
from io import BytesIO
from pypdf import PdfReader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Suppress Hugging Face symlink and telemetry warnings on Windows
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def download_and_extract_pdf(pdf_url: str) -> str:
    """Downloads a PDF from a URL in memory and extracts all text."""
    print(f"Downloading policy statement from: {pdf_url}")
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    response = requests.get(pdf_url, headers=headers)
    response.raise_for_status()

    # Read PDF bytes from memory without saving clutter to disk
    pdf_file = BytesIO(response.content)
    reader = PdfReader(pdf_file)

    full_text = ""
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text:
            full_text += text + "\n"

    print(f"Extracted {len(reader.pages)} pages ({len(full_text)} characters).")
    return full_text


def chunk_text(text: str, max_chars: int = 2500) -> list:
    """Splits long policy documents into character blocks for transformer limits."""
    paragraphs = text.split("\n")
    chunks = []
    current_chunk = ""

    for p in paragraphs:
        if len(current_chunk) + len(p) < max_chars:
            current_chunk += p + "\n"
        else:
            chunks.append(current_chunk)
            current_chunk = p + "\n"
    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def summarize_central_bank_policy(pdf_url: str):
    # 1. Fetch and extract raw text from PDF
    raw_text = download_and_extract_pdf(pdf_url)

    print("Loading Hugging Face model and tokenizer (sshleifer/distilbart-cnn-12-6)...")
    model_name = "sshleifer/distilbart-cnn-12-6"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    # 2. Chunk text for Map-Reduce processing
    text_chunks = chunk_text(raw_text, max_chars=2500)
    print(f"Split document into {len(text_chunks)} sections for summarization...")

    chunk_summaries = []
    for idx, chunk in enumerate(text_chunks):
        if len(chunk.strip()) < 100:
            continue  # Skip tiny headers/footers

        print(f"Summarizing section {idx + 1}/{len(text_chunks)}...")
        inputs = tokenizer(chunk, max_length=1024, return_tensors="pt", truncation=True)

        summary_ids = model.generate(
            inputs["input_ids"],
            max_length=130,
            min_length=30,
            do_sample=False
        )
        summary_text = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        chunk_summaries.append(summary_text)

    # 3. Reduce Step: Combine section summaries into a final macro executive brief
    combined_summaries = " ".join(chunk_summaries)

    print("Generating final macroeconomic policy brief...")
    final_inputs = tokenizer(combined_summaries, max_length=1024, return_tensors="pt", truncation=True)
    final_summary_ids = model.generate(
        final_inputs["input_ids"],
        max_length=150,
        min_length=60,
        do_sample=False
    )

    return tokenizer.decode(final_summary_ids[0], skip_special_tokens=True)


if __name__ == "__main__":
    # Target URL: A sample central bank PDF link (Replace with any live PDF link)
    # Updated, working SARB MPC PDF URL
    sample_pdf_url = "https://www.federalreserve.gov/econres/feds/files/2026074pap.pdf"

    try:
        policy_brief = summarize_central_bank_policy(sample_pdf_url)
        print("\n" + "=" * 50)
        print("MACROECONOMIC POLICY EXECUTIVE SUMMARY")
        print("=" * 50)
        print(policy_brief)
    except Exception as e:
        print(f"An error occurred during execution: {e}")