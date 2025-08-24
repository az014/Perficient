# query_data.py
import argparse
import os 
from langchain.prompts import ChatPromptTemplate
from langchain_chroma import Chroma
from get_embedding_function import get_embedding_function
from openai import OpenAI

# Path to persisted Chroma DB
CHROMA_PATH = "chroma"

# LM Studio API config
LMSTUDIO_BASE = os.getenv("LMSTUDIO_BASE", "http://localhost:1234/v1")
LMSTUDIO_API_KEY = os.getenv("OPENAI_API_KEY", "lm-studio")  # dummy key works for LM Studio
LMSTUDIO_MODEL = os.getenv("LMSTUDIO_MODEL", "meta-llama-3.1-8b-instruct")

# Prompt template
PROMPT_TEMPLATE = """
You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know."

Context:
{context}

---
Question: {question}
Answer:
"""

def query_rag(query_text: str, k: int = 3) -> str:
    # Load embeddings + database
    embedding_function = get_embedding_function()
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    # Search top-k docs
    results = db.similarity_search_with_score(query_text, k=k)

    if not results:
        print("⚠️ No relevant documents found in Chroma DB.")
        return "No context available to answer."

    # Build context
    context_text = "\n\n---\n\n".join([doc.page_content for doc, _ in results])

    # Format prompt
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE).format(
        context=context_text, question=query_text
    )

    # LM Studio client (OpenAI-compatible)
    client = OpenAI(base_url=LMSTUDIO_BASE, api_key=LMSTUDIO_API_KEY)

    try:
        resp = client.chat.completions.create(
            model=LMSTUDIO_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        answer = resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"⚠️ LM Studio API Error: {e}")
        return "Error generating response."

    # Sources
    sources = [doc.metadata.get("id", None) for doc, _ in results]

    # Print result
    print(f"\nResponse:\n{answer}\n\nSources: {sources}")
    return answer

def main():
    parser = argparse.ArgumentParser(description="Run RAG queries with LM Studio")
    parser.add_argument("query_text", type=str, nargs="?", help="The query text.")
    parser.add_argument("--k", type=int, default=3, help="Number of docs to retrieve")
    args = parser.parse_args()

    query_text = args.query_text or input("Enter your query: ")
    query_rag(query_text, k=args.k)

if __name__ == "__main__":
    main()