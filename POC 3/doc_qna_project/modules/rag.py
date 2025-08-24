import os
import json
import numpy as np
from modules.embeddings import embed_texts
from modules.vectorstore import search

# builds retrieval results with metadata + snippets
def retrieve(query, index, chunks, metas, top_k=6):
    qv = embed_texts([query])
    ids, scores = search(index, qv, top_k=top_k)
    results = []
    for j, idx in enumerate(ids):
        if idx < 0 or idx >= len(chunks):
            continue
        m = metas[idx]
        item = {
            "doc_id": m.get("doc_id"),
            "page": m.get("page"),
            "score": float(scores[j]),
            "snippet": chunks[idx][:400]
        }
        results.append(item)
    return results

# optional: call OpenAI if key present; else return concatenated snippets
def answer(query, retrieved, use_openai_if_available=True):
    api_key = os.environ.get("OPENAI_API_KEY")
    if use_openai_if_available and api_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            context_parts = []
            for r in retrieved:
                line = "[doc=" + str(r.get("doc_id")) + " page=" + str(r.get("page")) + "] " + str(r.get("snippet"))
                context_parts.append(line)
            context = "\n\n".join(context_parts)
            system_msg = "You are a precise assistant. Only answer using the provided context. If not found, say 'Not found'."
            user_msg = "QUESTION:\n" + query + "\n\nCONTEXT:\n" + context

            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "system", "content": system_msg},
                          {"role": "user", "content": user_msg}],
                temperature=0
            )
            text = resp.choices[0].message.content
            return text
        except Exception as e:
            # fall back if OpenAI fails
            pass

    # fallback: simple extractive answer (concatenate snippets)
    joined = []
    for r in retrieved:
        line = "[doc=" + str(r.get("doc_id")) + " page=" + str(r.get("page")) + "] " + str(r.get("snippet"))
        joined.append(line)
    return "No LLM used. Showing relevant snippets:\n\n" + "\n\n".join(joined)

def package_output(query, answer_text, retrieved, doclink_base=None):
    # build JSON-friendly result
    out = {
        "query": query,
        "answer": answer_text,
        "sources": []
    }
    for r in retrieved:
        item = {
            "doc_id": r.get("doc_id"),
            "page": r.get("page"),
            "score": r.get("score"),
            "snippet": r.get("snippet")
        }
        if doclink_base:
            # if you have a base url or path, attach a link
            item["doclink"] = doclink_base.rstrip("/") + "/" + str(r.get("doc_id"))
        out["sources"].append(item)
    return out
