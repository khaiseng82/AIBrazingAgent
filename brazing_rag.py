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

PDF_PATH = Path(
    r"C:\Users\user\Desktop\refDocument\stdDoc.pdf"
)

OLLAMA_URL = "http://localhost:11434"

# Use a responsive installed Ollama chat model by default.
# Override with: set OLLAMA_CHAT_MODEL=qwen3:8b
CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2:latest")

# Embedding model used to search the document
EMBEDDING_MODEL = "embeddinggemma"

# Saved local document index
INDEX_FILE = Path(__file__).with_name("brazing_document_index.json")

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200
TOP_K = 5


# ============================================================
# PDF processing
# ============================================================

def extract_pdf_text(pdf_path: Path) -> list[dict]:
    """
    Extract text page by page from the PDF.
    """

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found:\n{pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages: list[dict] = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = clean_text(text)

        if text:
            pages.append(
                {
                    "page": page_number,
                    "text": text,
                }
            )

    if not pages:
        raise ValueError(
            "No readable text was found in the PDF. "
            "The PDF may contain scanned images and may require OCR."
        )

    return pages


def clean_text(text: str) -> str:
    """
    Remove unnecessary spaces and blank lines.
    """

    lines = []

    for line in text.splitlines():
        cleaned_line = " ".join(line.split())

        if cleaned_line:
            lines.append(cleaned_line)

    return "\n".join(lines)


def split_into_chunks(pages: list[dict]) -> list[dict]:
    """
    Split each PDF page into overlapping text chunks.
    """

    chunks: list[dict] = []

    for page_data in pages:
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
                        "page": page_number,
                        "chunk": chunk_number,
                        "text": chunk_text,
                    }
                )

            if end >= len(text):
                break

            start = end - CHUNK_OVERLAP
            chunk_number += 1

    return chunks


# ============================================================
# Ollama API
# ============================================================

def check_ollama() -> None:
    """
    Confirm that the Ollama server is available.
    """

    try:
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
    Create embeddings through Ollama's /api/embed endpoint.
    The API accepts multiple input texts in one request.
    """

    response = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBEDDING_MODEL,
            "input": texts,
        },
        timeout=300,
    )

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
    Ask Ollama using only the retrieved document context.
    """

    system_prompt = """
You are a technical assistant specialising in the document
"Standard Document For Brazing Framework and CAPA Analysis".

Rules:

1. Answer using only the provided document context.
2. Do not invent standards, limits, procedures, measurements or requirements.
3. If the answer is not contained in the provided context, say:
   "I cannot find this information in the Brazing Framework and CAPA Analysis document."
4. Mention the relevant PDF page number whenever possible.
5. Clearly separate:
   - Document requirement
   - Explanation
   - Recommended action
6. Keep the answer clear and suitable for technicians and engineers.
"""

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
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0.1,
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
    Extract, split and embed the PDF.
    Save the resulting index locally.
    """

    print("\nReading PDF...")
    pages = extract_pdf_text(PDF_PATH)

    print(f"Extracted text from {len(pages)} pages.")

    chunks = split_into_chunks(pages)

    print(f"Created {len(chunks)} document chunks.")
    print("Creating embeddings...")

    batch_size = 20
    all_embeddings: list[list[float]] = []

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        batch_texts = [item["text"] for item in batch]

        batch_embeddings = create_embeddings(batch_texts)
        all_embeddings.extend(batch_embeddings)

        completed = min(start + batch_size, len(chunks))

        print(
            f"Embedded {completed}/{len(chunks)} chunks",
            end="\r",
        )

    print()

    for chunk, embedding in zip(chunks, all_embeddings):
        chunk["embedding"] = embedding

    index_data = {
        "pdf_path": str(PDF_PATH),
        "embedding_model": EMBEDDING_MODEL,
        "chunks": chunks,
    }

    with INDEX_FILE.open("w", encoding="utf-8") as file:
        json.dump(index_data, file, ensure_ascii=False)

    print(f"Document index saved to:\n{INDEX_FILE.resolve()}\n")

    return chunks


def load_document_index() -> list[dict]:
    """
    Load an existing index or rebuild it when necessary.
    """

    if not INDEX_FILE.exists():
        return build_document_index()

    try:
        with INDEX_FILE.open("r", encoding="utf-8") as file:
            index_data = json.load(file)

        saved_pdf_path = index_data.get("pdf_path")
        saved_embedding_model = index_data.get("embedding_model")

        if saved_pdf_path != str(PDF_PATH):
            print("PDF path has changed. Rebuilding the index.")
            return build_document_index()

        if saved_embedding_model != EMBEDDING_MODEL:
            print("Embedding model has changed. Rebuilding the index.")
            return build_document_index()

        chunks = index_data.get("chunks", [])

        if not chunks:
            print("The saved index is empty. Rebuilding it.")
            return build_document_index()

        print(f"Loaded {len(chunks)} chunks from the saved index.")

        return chunks

    except (json.JSONDecodeError, OSError, KeyError):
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
    Calculate cosine similarity between two embeddings.
    """

    array_a = np.asarray(vector_a, dtype=np.float32)
    array_b = np.asarray(vector_b, dtype=np.float32)

    denominator = np.linalg.norm(array_a) * np.linalg.norm(array_b)

    if denominator == 0:
        return 0.0

    return float(np.dot(array_a, array_b) / denominator)


def search_document(
    question: str,
    chunks: list[dict],
    top_k: int = TOP_K,
) -> list[dict]:
    """
    Find the document chunks most closely related to the question.
    """

    question_embedding = create_embeddings([question])[0]

    scored_chunks = []

    for chunk in chunks:
        similarity = cosine_similarity(
            question_embedding,
            chunk["embedding"],
        )

        scored_chunks.append(
            {
                "page": chunk["page"],
                "chunk": chunk["chunk"],
                "text": chunk["text"],
                "score": similarity,
            }
        )

    scored_chunks.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return scored_chunks[:top_k]


def create_context(results: list[dict]) -> str:
    """
    Format retrieved sections for the language model.
    """

    context_sections = []

    for result in results:
        section = (
            f"[PDF Page {result['page']}, "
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
    Decide whether a question should be sent to the Brazing RAG system.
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

    normalized_question = question.lower()

    return any(
        keyword in normalized_question
        for keyword in keywords
    )


# ============================================================
# Main chat
# ============================================================

def main() -> None:
    print("=" * 65)
    print("Brazing Framework and CAPA Analysis Assistant")
    print("=" * 65)

    check_ollama()
    chunks = load_document_index()

    print("\nAsk a question about the Brazing Framework document.")
    print("Type 'exit' to close the program.")
    print("Type 'reindex' to rebuild the PDF index.\n")
    print(f"Using Ollama chat model: {CHAT_MODEL}\n")

    while True:
        question = input("You: ").strip()

        if not question:
            continue

        if question.lower() in {"exit", "quit"}:
            print("Assistant: Goodbye.")
            break

        if question.lower() == "reindex":
            chunks = build_document_index()
            continue

        if not is_brazing_document_question(question):
            print(
                "\nAssistant: This assistant is configured only for "
                "questions concerning the Brazing Framework and "
                "CAPA Analysis document.\n"
            )
            continue

        try:
            print("\nSearching document sections...")
            results = search_document(question, chunks)
            context = create_context(results)

            print(f"Asking Ollama ({CHAT_MODEL})...")
            answer = ask_ollama(question, context)

            print(f"\nAssistant:\n{answer}\n")

            print("Retrieved document sections:")

            for result in results:
                print(
                    f"  Page {result['page']} | "
                    f"Similarity: {result['score']:.3f}"
                )

            print()

        except requests.RequestException as error:
            print(f"\nOllama API error: {error}\n")

        except Exception as error:
            print(f"\nError: {error}\n")


if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        print("\nProgram stopped.")

    except Exception as error:
        print(f"\nStartup error: {error}")
        sys.exit(1)
