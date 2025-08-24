import os
import json
import csv
from pathlib import Path

from modules.chunker import chunk_text
from modules.embeddings import embed_texts
from modules.vectorstore import build_faiss_index, save_index, load_index
from modules.rag import retrieve, answer, package_output
from extractor import extract_document

BASE_DIR = Path(__file__).parent.resolve()
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
IDX_DIR = BASE_DIR / "index"

def ensure_dirs():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_DIR.exists():
        raise FileNotFoundError("'data' folder not found. Please add your documents to the 'data' directory.")

    print("Data directory:", DATA_DIR)
    print("Files found:")
    for f in DATA_DIR.iterdir():
        if f.is_file():
            print(" - " + f.name)

def index_all():
    print("Starting indexing process...")
    all_chunks = []
    all_meta = []

    for i, file in enumerate(sorted(DATA_DIR.iterdir())):
        if not file.is_file():  
            continue

        doc_id = "doc_" + str(i + 1)
        print("Processing:", file.name)

        try:
            texts, pages = extract_document(str(file))
        except Exception as e:
            print("Skipping", file.name, "due to error:", str(e))
            continue

        for j, text in enumerate(texts):
            chunks = chunk_text(text, size=1000, overlap=150)
            for k, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                all_meta.append({
                    "doc_id": doc_id,
                    "file": file.name,
                    "page": pages[j],
                    "chunk_id": k
                })

    if not all_chunks:
        raise RuntimeError("No chunks to index. Please check your documents.")

    print("Total chunks to index:", len(all_chunks))
    vectors = embed_texts(all_chunks)
    index = build_faiss_index(vectors)
    save_index(index, all_meta, all_chunks, out_dir=IDX_DIR)
    print("Indexing complete.")

def ask(query, top_k=5):
    print("Running query:", query)

    index, meta, chunks = load_index(IDX_DIR)
    retrieved = retrieve(query, index, chunks, meta, top_k=top_k)
    response = answer(query, retrieved, use_openai_if_available=True)
    payload = package_output(query, response, retrieved, doclink_base=None)

    json_path = OUT_DIR / "answer.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    csv_path = OUT_DIR / "sources.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["doc_id", "file", "page", "score", "snippet"])
        for r in retrieved:
            file_name = ""
            for m in meta:
                if m["doc_id"] == r["doc_id"]:
                    file_name = m["file"]
                    break
            writer.writerow([r["doc_id"], file_name, r["page"], r["score"], r["snippet"]])

    print("Answer saved to:", json_path)
    print("Sources saved to:", csv_path)

if __name__ == "__main__":
    ensure_dirs()

    if not (IDX_DIR / "vectors.faiss").exists():
        index_all()

    ask("What is the invoice number and total amount?")
