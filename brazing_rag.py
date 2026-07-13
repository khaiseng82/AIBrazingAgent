from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import requests
from pypdf import PdfReader


# ============================================================
# Configuration
# ============================================================

# IMPORTANT:
# Store all reference PDFs in this folder. The assistant will index every
# .pdf file in the folder and rebuild the index when files are added,
# removed or changed.
PDF_FOLDER = Path(
    r"C:\Users\user\Desktop\refDocument"
)

# Ollama normally runs locally on port 11434.
OLLAMA_URL = "http://localhost:11434"

# Chat model used to generate the final answer.
# The environment variable lets you change the model without
# modifying this Python file.
# Windows Command Prompt example:
#   set OLLAMA_CHAT_MODEL=qwen3:8b
CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2:latest")

# Embedding model used to convert document text and questions
# into vectors for semantic similarity searching.
EMBEDDING_MODEL = "embeddinggemma"

# The generated document index is saved beside this Python file.
# Saving the index avoids rebuilding all PDF embeddings every time.
INDEX_FILE = Path(__file__).with_name("brazing_document_index.json")

# Number of characters placed in each document chunk.
CHUNK_SIZE = 1200

# Number of characters repeated between neighbouring chunks.
# Overlap helps prevent information at a chunk boundary from being lost.
CHUNK_OVERLAP = 200

# Number of the most relevant chunks passed to the chat model.
TOP_K = 5


# ============================================================
# PDF processing
# ============================================================

def discover_pdf_files() -> list[Path]:
    """
    Find every PDF file in the configured reference folder.
    """

    if not PDF_FOLDER.exists():
        raise FileNotFoundError(f"PDF folder not found:\n{PDF_FOLDER}")

    if not PDF_FOLDER.is_dir():
        raise NotADirectoryError(f"PDF path is not a folder:\n{PDF_FOLDER}")

    pdf_files = sorted(
        path
        for path in PDF_FOLDER.glob("*.pdf")
        if path.is_file()
    )

    if not pdf_files:
        raise FileNotFoundError(
            "No PDF files were found in the reference folder:\n"
            f"{PDF_FOLDER}"
        )

    return pdf_files


def build_pdf_fingerprint(pdf_files: list[Path]) -> list[dict]:
    """
    Create metadata used to detect when the reference folder changed.
    """

    fingerprint = []

    for pdf_path in pdf_files:
        stat = pdf_path.stat()
        fingerprint.append(
            {
                "name": pdf_path.name,
                "path": str(pdf_path),
                "size": stat.st_size,
                "modified": stat.st_mtime,
            }
        )

    return fingerprint


def extract_pdf_text(pdf_path: Path) -> list[dict]:
    """
    Extract readable text page by page from the PDF.

    Returns a list such as:
    [
        {"page": 1, "text": "Page-one text..."},
        {"page": 2, "text": "Page-two text..."},
    ]
    """

    # Stop early and show a useful error if the configured PDF is missing.
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found:\n{pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages: list[dict] = []

    # enumerate(..., start=1) makes the page number match the PDF viewer.
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = clean_text(text)

        # Ignore pages that contain no readable text.
        if text:
            pages.append(
                {
                    "source": pdf_path.name,
                    "page": page_number,
                    "text": text,
                }
            )

    # pypdf cannot extract text from many scanned-image PDFs.
    # Such documents normally need OCR before this program can index them.
    if not pages:
        raise ValueError(
            "No readable text was found in the PDF. "
            "The PDF may contain scanned images and may require OCR."
        )

    return pages


def clean_text(text: str) -> str:
    """
    Remove repeated spaces and empty lines from extracted PDF text.
    """

    lines = []

    for line in text.splitlines():
        # split() removes repeated whitespace; join() restores single spaces.
        cleaned_line = " ".join(line.split())

        if cleaned_line:
            lines.append(cleaned_line)

    return "\n".join(lines)


def split_into_chunks(pages: list[dict]) -> list[dict]:
    """
    Split every PDF page into overlapping text chunks.

    Smaller chunks make semantic search more accurate because each
    chunk usually covers one limited topic rather than an entire PDF.
    """

    chunks: list[dict] = []

    for page_data in pages:
        source = page_data["source"]
        page_number = page_data["page"]
        text = page_data["text"]

        start = 0
        chunk_number = 1

        while start < len(text):
            end = min(start + CHUNK_SIZE, len(text))
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    {
                        "source": source,
                        "page": page_number,
                        "chunk": chunk_number,
                        "text": chunk_text,
                    }
                )

            # Stop when the final part of the page has been processed.
            if end >= len(text):
                break

            # Move backwards by CHUNK_OVERLAP so that the next chunk
            # repeats a small part of the previous chunk.
            start = end - CHUNK_OVERLAP
            chunk_number += 1

    return chunks


# ============================================================
# Ollama API
# ============================================================

def check_ollama() -> None:
    """
    Confirm that the local Ollama server is running and reachable.
    """

    try:
        # /api/tags returns the list of locally installed Ollama models.
        response = requests.get(
            f"{OLLAMA_URL}/api/tags",
            timeout=10,
        )
        response.raise_for_status()

    except requests.RequestException as error:
        raise ConnectionError(
            "Cannot connect to Ollama.\n"
            "Make sure Ollama is running at http://localhost:11434"
        ) from error


def create_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Convert one or more text strings into numerical embedding vectors.

    The same embedding model must be used for both document chunks
    and user questions so their vectors can be compared correctly.
    """

    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBEDDING_MODEL,
            "input": texts,
        },
        timeout=300,
    )

    # Raise an exception for HTTP errors such as 404 or 500.
    response.raise_for_status()
    result = response.json()

    embeddings = result.get("embeddings")

    if not embeddings:
        raise RuntimeError(
            f"Ollama did not return embeddings.\nResponse: {result}"
        )

    return embeddings


def ask_ollama(question: str, context: str) -> str:
    """
    Ask the Ollama chat model to answer using retrieved PDF context only.
    """

    # This system prompt limits the model to the supplied document content.
    # It reduces hallucination but does not completely guarantee accuracy.
    system_prompt = """
You are a technical assistant specialising in the reference documents
for Brazing Framework and CAPA Analysis.

Rules:

1. Answer using only the provided document context.
2. Do not invent standards, limits, procedures, measurements or requirements.
3. If the answer is not contained in the provided context, say:
   "I cannot find this information in the Brazing Framework and CAPA Analysis document."
4. Mention the relevant source document and PDF page number whenever possible.
5. Clearly separate:
   - Document requirement
   - Explanation
   - Recommended action
6. Keep the answer clear and suitable for technicians and engineers.
"""

    # The retrieved document chunks and user's question are combined
    # into one prompt before being sent to the chat model.
    user_prompt = f"""
DOCUMENT CONTEXT
================
{context}

USER QUESTION
=============
{question}

Answer the question using only the document context above.
"""

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            # False means Ollama returns one complete JSON response.
            "stream": False,
            # Disable visible reasoning for models that support this option.
            "think": False,
            "options": {
                # Low temperature makes answers more consistent and factual.
                "temperature": 0.1,
                # Maximum approximate number of tokens generated.
                "num_predict": 700,
            },
        },
        timeout=120,
    )

    response.raise_for_status()
    result = response.json()

    message = result.get("message", {})
    answer = message.get("content", "").strip()
    thinking = message.get("thinking", "").strip()

    # Some reasoning models may return content only in the thinking field.
    if not answer and thinking:
        answer = thinking

    if not answer:
        raise RuntimeError(
            f"Ollama returned an empty answer.\nResponse: {result}"
        )

    return answer


# ============================================================
# Index creation and loading
# ============================================================

def build_document_index() -> list[dict]:
    """
    Read the PDFs, split them into chunks, create embeddings and save them.

    This operation can take time, but it normally only runs during the
    first launch or when the index must be rebuilt.
    """

    pdf_files = discover_pdf_files()
    pdf_fingerprint = build_pdf_fingerprint(pdf_files)
    all_pages: list[dict] = []

    print(f"\nReading {len(pdf_files)} PDF file(s)...")

    for pdf_path in pdf_files:
        pages = extract_pdf_text(pdf_path)
        all_pages.extend(pages)
        print(f"  {pdf_path.name}: extracted {len(pages)} readable page(s).")

    chunks = split_into_chunks(all_pages)

    print(f"Created {len(chunks)} document chunks.")
    print("Creating embeddings...")

    # Process chunks in batches instead of sending the entire PDF at once.
    batch_size = 20
    all_embeddings: list[list[float]] = []

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        batch_texts = [item["text"] for item in batch]

        batch_embeddings = create_embeddings(batch_texts)
        all_embeddings.extend(batch_embeddings)

        completed = min(start + batch_size, len(chunks))

        # end="\r" rewrites the same console line to show progress.
        print(
            f"Embedded {completed}/{len(chunks)} chunks",
            end="\r",
        )

    print()

    # Attach each generated vector to its matching chunk.
    for chunk, embedding in zip(chunks, all_embeddings):
        chunk["embedding"] = embedding

    # Save metadata so the program can detect important configuration changes.
    index_data = {
        "pdf_folder": str(PDF_FOLDER),
        "pdf_files": pdf_fingerprint,
        "embedding_model": EMBEDDING_MODEL,
        "chunks": chunks,
    }

    with INDEX_FILE.open("w", encoding="utf-8") as file:
        json.dump(index_data, file, ensure_ascii=False)

    print(f"Document index saved to:\n{INDEX_FILE.resolve()}\n")

    return chunks


def load_document_index(verbose: bool = True) -> list[dict]:
    """
    Load a saved index or automatically rebuild it when required.
    """

    # The first program run will not have an index file yet.
    if not INDEX_FILE.exists():
        return build_document_index()

    try:
        with INDEX_FILE.open("r", encoding="utf-8") as file:
            index_data = json.load(file)

        pdf_files = discover_pdf_files()
        current_pdf_fingerprint = build_pdf_fingerprint(pdf_files)
        saved_pdf_folder = index_data.get("pdf_folder")
        saved_pdf_fingerprint = index_data.get("pdf_files")
        saved_embedding_model = index_data.get("embedding_model")

        # Rebuild if the code is now pointing to another reference folder.
        if saved_pdf_folder != str(PDF_FOLDER):
            print("PDF folder has changed. Rebuilding the index.")
            return build_document_index()

        # Rebuild if PDFs were added, removed, renamed or modified.
        if saved_pdf_fingerprint != current_pdf_fingerprint:
            print("Reference PDF files changed. Rebuilding the index.")
            return build_document_index()

        # Embeddings from different models should not be mixed.
        if saved_embedding_model != EMBEDDING_MODEL:
            print("Embedding model has changed. Rebuilding the index.")
            return build_document_index()

        chunks = index_data.get("chunks", [])

        if not chunks:
            print("The saved index is empty. Rebuilding it.")
            return build_document_index()

        if verbose:
            print(f"Loaded {len(chunks)} chunks from the saved index.")

        return chunks

    except (json.JSONDecodeError, OSError, KeyError):
        # If the JSON file is damaged or unreadable, generate a clean index.
        print("The saved index is invalid. Rebuilding it.")
        return build_document_index()


# ============================================================
# Semantic document search
# ============================================================

def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float],
) -> float:
    """
    Calculate similarity between two embedding vectors.

    A larger score means the two pieces of text are more semantically related.
    """

    array_a = np.asarray(vector_a, dtype=np.float32)
    array_b = np.asarray(vector_b, dtype=np.float32)

    denominator = np.linalg.norm(array_a) * np.linalg.norm(array_b)

    # Prevent division by zero for an invalid or empty vector.
    if denominator == 0:
        return 0.0

    return float(np.dot(array_a, array_b) / denominator)


def search_document(
    question: str,
    chunks: list[dict],
    top_k: int = TOP_K,
) -> list[dict]:
    """
    Find the document chunks most closely related to the user's question.
    """

    # Convert the user question into a vector using the same embedding model.
    question_embedding = create_embeddings([question])[0]

    scored_chunks = []

    # Compare the question vector with every saved document vector.
    for chunk in chunks:
        similarity = cosine_similarity(
            question_embedding,
            chunk["embedding"],
        )

        scored_chunks.append(
            {
                "source": chunk["source"],
                "page": chunk["page"],
                "chunk": chunk["chunk"],
                "text": chunk["text"],
                "score": similarity,
            }
        )

    # Highest similarity scores should appear first.
    scored_chunks.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    # Return only the best-matching chunks.
    return scored_chunks[:top_k]


def create_context(results: list[dict]) -> str:
    """
    Format retrieved chunks into a readable context for the chat model.
    """

    context_sections = []

    for result in results:
        # Include page and section labels so the model can cite the source page.
        section = (
            f"[{result['source']}, Page {result['page']}, "
            f"Section {result['chunk']}]\n"
            f"{result['text']}"
        )

        context_sections.append(section)

    return "\n\n------------------------------\n\n".join(
        context_sections
    )


# ============================================================
# Keyword routing
# ============================================================

def is_brazing_document_question(question: str) -> bool:
    """
    Check whether the question appears related to the brazing document.

    This is a simple keyword filter. It prevents unrelated questions from
    being sent to the RAG search and language model.
    """

    keywords = [
        "brazing",
        "capa",
        "corrective action",
        "preventive action",
        "brazing framework",
        "brazing defect",
        "joint defect",
        "braze joint",
        "flux",
        "filler metal",
        "root cause",
        "nonconformance",
        "non-conformance",
    ]

    # Lowercase matching makes the check case-insensitive.
    normalized_question = question.lower()

    return any(
        keyword in normalized_question
        for keyword in keywords
    )


# ============================================================
# Main chat
# ============================================================

def main() -> None:
    """
    Start the command-line Brazing RAG assistant.
    """

    print("=" * 65)
    print("Brazing Framework and CAPA Analysis Assistant")
    print("=" * 65)

    # Verify Ollama before loading or creating embeddings.
    check_ollama()

    # Load the saved index, or build it automatically on the first run.
    chunks = load_document_index()

    print("\nAsk a question about the Brazing Framework reference documents.")
    print("Type 'exit' to close the program.")
    print("Type 'reindex' to rebuild the PDF index.\n")
    print(f"Using Ollama chat model: {CHAT_MODEL}\n")

    # Continue accepting questions until the user enters exit or quit.
    while True:
        question = input("You: ").strip()

        # Ignore an empty input and ask again.
        if not question:
            continue

        if question.lower() in {"exit", "quit"}:
            print("Assistant: Goodbye.")
            break

        # Rebuild the embeddings after changing the PDF folder content.
        if question.lower() == "reindex":
            chunks = build_document_index()
            continue

        # Reject questions that do not contain any configured keywords.
        if not is_brazing_document_question(question):
            print(
                "\nAssistant: This assistant is configured only for "
                "questions concerning the Brazing Framework and "
                "CAPA Analysis reference documents.\n"
            )
            continue

        try:
            # Refresh the index if PDFs were added, removed or changed while
            # the assistant was already running.
            chunks = load_document_index(verbose=False)

            # Step 1: Retrieve the most relevant PDF chunks.
            print("\nSearching document sections...")
            results = search_document(question, chunks)

            # Step 2: Format those chunks as context for the language model.
            context = create_context(results)

            # Step 3: Ask Ollama to answer using only the retrieved context.
            print(f"Asking Ollama ({CHAT_MODEL})...")
            answer = ask_ollama(question, context)

            print(f"\nAssistant:\n{answer}\n")

            # Display retrieval scores for checking and troubleshooting.
            print("Retrieved document sections:")

            for result in results:
                print(
                    f"  {result['source']} | "
                    f"Page {result['page']} | "
                    f"Similarity: {result['score']:.3f}"
                )

            print()

        except requests.RequestException as error:
            # Handles HTTP and connection errors from the Ollama API.
            print(f"\nOllama API error: {error}\n")

        except Exception as error:
            # Prevents one failed question from immediately closing the app.
            print(f"\nError: {error}\n")


# This condition prevents main() from running if this file is imported
# into another Python module. It runs only when this file is executed directly.
if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        # Allows the user to stop the program safely with Ctrl+C.
        print("\nProgram stopped.")

    except Exception as error:
        # Handles startup errors such as a missing PDF or unavailable Ollama.
        print(f"\nStartup error: {error}")
        sys.exit(1)
