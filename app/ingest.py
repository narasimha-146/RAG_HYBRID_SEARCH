import requests
import os
from uuid import uuid4
from unstructured.partition.pdf import partition_pdf

from app.chunking import chunk_text
from app.embeddings import produce_embeddings
from app.retriever import index, bm25
from app.utils import extract_clean_context


# ---------- DOWNLOAD PDFs ----------
def download_pdfs():
    base_url = "https://github.com/pinecone-io/examples/raw/main/learn/generation/rag-for-hybrid/"
    files = ["freshdiskann_paper.pdf", "hnsw_paper.pdf", "ivfpq_paper.pdf"]

    os.makedirs("data", exist_ok=True)

    for f in files:
        path = f"data/{f}"
        if not os.path.exists(path):
            res = requests.get(base_url + f)
            if res.status_code == 200:
                with open(path, "wb") as file:
                    file.write(res.content)
                print(f"Downloaded {f}")
            else:
                print(f"Failed to download {f}")


# ---------- CLEANING ----------
def clean_text(elements):
    cleaned = []
    for el in elements:
        if hasattr(el, "text") and el.text:
            text = el.text.strip().replace("\n", " ")
            if len(text) > 50 and not text.startswith("."):
                cleaned.append(text)
    return cleaned


# ---------- INGEST ----------
def ingest():
    download_pdfs()

    all_chunks = []

    for file in os.listdir("data"):
        if file.endswith(".pdf"):
            path = os.path.join("data", file)

            # NOTE: partition_pdf requires poppler, tesseract, and libmagic
            elements = partition_pdf(path)
            cleaned = clean_text(elements)

            full_text = " ".join(cleaned)

            chunks = chunk_text(full_text)
            chunks = [c.page_content for c in chunks]

            all_chunks.extend(chunks)

    print(f"Total chunks: {len(all_chunks)}")
    
    if not all_chunks:
        print("No chunks found. Skipping ingestion.")
        return

    # Fit BM25 and get sparse vectors
    print("Generating sparse vectors...")
    bm25.fit(all_chunks)
    bm25.dump("bm25_model.json")
    sparse_vectors = bm25.encode_documents(all_chunks)

    # Generate dense vectors
    print("Generating dense vectors...")
    embeddings = produce_embeddings(all_chunks)

    # Upload to Pinecone
    print("Uploading to Pinecone...")
    vectors = []
    for i, chunk in enumerate(all_chunks):
        vectors.append({
            "id": str(uuid4()),
            "values": embeddings[i],
            "sparse_values": sparse_vectors[i],
            "metadata": {"text": chunk}
        })

    index.upsert(vectors=vectors)
    print("Data uploaded to Pinecone")
