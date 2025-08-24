import os
import json
import csv
from pathlib import Path

from modules.chunker import chunk_text
from modules.embeddings import embed_texts
from modules.vectorstore import build_faiss_index, save_index, load_index
from modules.rag import retrieve, answer, package_output
from extractor import extract_document  # your existing extractor (EasyOCR)

DATA_DIR = Path("data")
OUT_DIR = Path("outputs")
IDX_DIR = "index"

def ensure_dirs():
    if not OUT_DIR.exists():
        OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_DIR.exists():
        raise FileNotFoundError("data folder not found")

def index_all():
    print("== Indexing documents ==")
    all_chunks = []
    all_meta = []
    for i, file in enumerate(sorted(DATA_DIR.iterdir())):
        if not file.is_file():
            continue
        doc_id = "doc_" + str(i + 1)
        try:
            texts, pages = extract_document(str(file))
        except Exception as e:
            print("Skipping " + file.name + " due to error: " + str(e))
            continue
        for j, text in enumerate(texts):
            chunks = chunk_text(text, size=1000, overlap=150)
            for k, ch in enumerate(chunks):
                all_chunks.append(ch)
                all_meta.append({"doc_id": doc_id, "file": file.name, "page": pages[j], "chunk_id": k})
    if not all_chunks:
        raise RuntimeError("no chunks to index")
    vecs = embed_texts(all_chunks)
    index = build_faiss_index(vecs)
    save_index(index, all_meta, all_chunks, out_dir=IDX_DIR)
    print("Indexed chunks: " + str(len(all_chunks)))

def ask(query, top_k=5):
    index, meta, chunks = load_index(IDX_DIR)
    retrieved = retrieve(query, index, chunks, meta, top_k=top_k)
    ans = answer(query, retrieved, use_openai_if_available=True)
    payload = package_output(query, ans, retrieved, doclink_base=None)
    # save JSON
    json_path = OUT_DIR / "answer.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    # save CSV (sources)
    csv_path = OUT_DIR / "sources.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["doc_id", "file", "page", "score", "snippet"])
        for r in retrieved:
            # try to lookup file name from meta by doc_id
            file_name = ""
            # pick first matching meta row
            for m in meta:
                if m.get("doc_id") == r.get("doc_id"):
                    file_name = m.get("file")
                    break
            writer.writerow([r.get("doc_id"), file_name, r.get("page"), r.get("score"), r.get("snippet")])
    print("Answer saved to " + str(json_path))
    print("Sources saved to " + str(csv_path))

if __name__ == "__main__":
    ensure_dirs()
    # first time: build index
    if not Path(IDX_DIR, "vectors.faiss").exists():
        index_all()
    # example query (edit as you like)
    print("Running example query...")
    ask("What is the invoice number and total amount?")
