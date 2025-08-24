from sentence_transformers import SentenceTransformer

_model_singleton = {"model": None}

def get_model(name="sentence-transformers/all-MiniLM-L6-v2"):
    if _model_singleton["model"] is None:
        _model_singleton["model"] = SentenceTransformer(name)
    return _model_singleton["model"]

def embed_texts(text_list, normalize=True):
    model = get_model()
    vecs = model.encode(text_list, convert_to_numpy=True, normalize_embeddings=normalize)
    return vecs
