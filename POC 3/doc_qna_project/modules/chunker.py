import re

def clean_text(t):
    if t is None:
        return ""
    t = t.replace("\x00", " ")
    t = re.sub(r"\s+", " ", t)
    return t.strip()

def chunk_text(text, size=1000, overlap=150):
    text = clean_text(text)
    chunks = []
    if not text:
        return chunks
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + size)
        chunks.append(text[start:end])
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks
