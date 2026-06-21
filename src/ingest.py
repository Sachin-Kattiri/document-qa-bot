import os
from pypdf import PdfReader
import docx
from tqdm import tqdm
import chromadb

from config import (
    GEMINI_API_KEY,
    DATA_DIR,
    DB_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)
from embeddings import GeminiEmbeddingFunction


def extract_pdf_pages(file_path: str) -> list[dict]:
    """
    Extracts text page-by-page from a PDF, tracking page numbers and file source.
    """
    extracted_data = []
    file_name = os.path.basename(file_path)

    try:
        reader = PdfReader(file_path)
        for index, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                clean_text = " ".join(text.split())
                extracted_data.append({
                    "text": clean_text,
                    "metadata": {
                        "source": file_name,
                        "page": index + 1
                    }
                })
    except Exception as e:
        print(f"Error reading PDF {file_name}: {e}")

    return extracted_data


def extract_docx_pages(file_path: str) -> list[dict]:
    """
    Extracts text from a DOCX file. DOCX has no native page concept,
    so the whole document is tracked under page 1.
    """
    extracted_data = []
    file_name = os.path.basename(file_path)

    try:
        document = docx.Document(file_path)
        full_text = " ".join(p.text for p in document.paragraphs if p.text.strip())
        if full_text.strip():
            extracted_data.append({
                "text": full_text,
                "metadata": {
                    "source": file_name,
                    "page": 1
                }
            })
    except Exception as e:
        print(f"Error reading DOCX {file_name}: {e}")

    return extracted_data


def load_all_documents(data_dir: str) -> list[dict]:
    """
    Scans the data directory and extracts text from all supported files.
    """
    all_pages = []

    if not os.path.isdir(data_dir):
        print(f"Data directory not found: {data_dir}")
        return all_pages

    for fname in sorted(os.listdir(data_dir)):
        fpath = os.path.join(data_dir, fname)
        if fname.lower().endswith(".pdf"):
            all_pages.extend(extract_pdf_pages(fpath))
        elif fname.lower().endswith(".docx"):
            all_pages.extend(extract_docx_pages(fpath))

    return all_pages


def chunk_extracted_pages(pages: list[dict], chunk_size: int = 1000, chunk_overlap: int = 200) -> list[dict]:
    """
    Splits page-level documents into smaller, overlapping chunks.
    Ensures that source metadata is carried over to every individual chunk.
    """
    chunks = []

    for page in pages:
        text = page["text"]
        metadata = page["metadata"]

        start = 0
        text_length = len(text)

        while start < text_length:
            end = min(start + chunk_size, text_length)
            chunk_text = text[start:end]

            chunks.append({
                "text": chunk_text,
                "metadata": {
                    "source": metadata["source"],
                    "page": metadata["page"],
                    "chunk_range": f"{start}-{end}"
                }
            })

            start += (chunk_size - chunk_overlap)

    return chunks


def save_to_vector_db(chunks: list[dict], db_path: str = DB_DIR):
    """
    Embeds text chunks and saves them into a persistent disk-based ChromaDB.
    """
    client = chromadb.PersistentClient(path=db_path)

    embedding_fn = GeminiEmbeddingFunction(
        api_key=GEMINI_API_KEY,
        model_name=EMBEDDING_MODEL
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"}
    )

    ids = [f"id_{i}" for i in range(len(chunks))]
    documents = [chunk["text"] for chunk in chunks]
    metadatas = [chunk["metadata"] for chunk in chunks]

    # Batch uploads to stay friendly with API rate limits
    batch_size = 25
    for i in tqdm(range(0, len(documents), batch_size), desc="Indexing"):
        collection.add(
            ids=ids[i:i + batch_size],
            documents=documents[i:i + batch_size],
            metadatas=metadatas[i:i + batch_size]
        )

    print(f"Successfully indexed {len(chunks)} chunks in the vector database.")


if __name__ == "__main__":
    if not GEMINI_API_KEY:
        raise SystemExit(
            "GEMINI_API_KEY not found. Add it to your .env file in the project root."
        )

    print("Loading documents...")
    pages = load_all_documents(DATA_DIR)
    print(f"Loaded {len(pages)} page(s) from {DATA_DIR}")

    if not pages:
        raise SystemExit(
            "No documents found. Add PDF/DOCX files to the data/ folder and try again."
        )

    print("Chunking...")
    chunks = chunk_extracted_pages(pages, CHUNK_SIZE, CHUNK_OVERLAP)
    print(f"Created {len(chunks)} chunk(s)")

    print("Embedding and saving to vector DB...")
    save_to_vector_db(chunks)
