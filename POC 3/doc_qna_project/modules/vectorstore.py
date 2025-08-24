import os
import json
import faiss
import numpy as np

def build_faiss_index(embeddings):
    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)  # works as cosine if embeddings normalized
    index.add(embeddings.astype(np.float32))
    return index

def save_index(index, meta_list, chunks, out_dir="index"):
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    faiss.write_index(index, os.path.join(out_dir, "vectors.faiss"))
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_list, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)

def load_index(in_dir="index"):
    index_path = os.path.join(in_dir, "vectors.faiss")
    meta_path = os.path.join(in_dir, "meta.json")
    chunks_path = os.path.join(in_dir, "chunks.json")
    if not (os.path.isfile(index_path) and os.path.isfile(meta_path) and os.path.isfile(chunks_path)):
        raise FileNotFoundError("index files not found in " + in_dir)
    index = faiss.read_index(index_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    return index, meta, chunks

def search(index, query_vec, top_k=5):
    D, I = index.search(query_vec.astype(np.float32), top_k)
    return I[0], D[0]
