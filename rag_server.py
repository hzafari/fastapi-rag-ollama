# rag_server.py
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader
from ollama import Client


# ---------------------------
# 1. PDF Loading
# ---------------------------
def load_pdf(path):
    reader = PdfReader(path)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text


# ---------------------------
# 2. Chunking
# ---------------------------
def chunk_text(text, chunk_size=300, overlap=50):
    words = text.split()
    chunks = []
    i = 0

    while i < len(words):
        chunk = words[i:i + chunk_size]
        chunks.append(" ".join(chunk))
        i += chunk_size - overlap

    return chunks


# ---------------------------
# 3. Build Vector Index
# ---------------------------
def build_vector_store(chunks):
    chroma_client = chromadb.Client()

    collection = chroma_client.create_collection(
        name="docs",
        embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    )

    collection.add(
        documents=chunks,
        ids=[str(i) for i in range(len(chunks))]
    )

    return collection


# ---------------------------
# 4. Retriever
# ---------------------------
def retrieve(query, collection, top_k=3):
    results = collection.query(
        query_texts=[query],
        n_results=top_k
    )
    return results["documents"][0]


# ---------------------------
# 5. Generator (Ollama)
# ---------------------------
#client = Client()
ollama_client = Client(host="http://host.docker.internal:11434")

def ollama_generate(prompt, model="tinyllama"):
    resp = ollama_client.generate(
        model=model,
        prompt=prompt
    )
    return resp['response']


# ---------------------------
# 6. Full RAG Pipeline
# ---------------------------
def rag_answer(query, collection, top_k=3, model="tinyllama"):
    contexts = retrieve(query, collection, top_k)
    context_str = "\n\n".join(contexts)

    prompt = f"""
You are an AI assistant. Use ONLY the information in the context to answer the question.
If the answer is not in the context, say: "I don’t know based on the provided document."
Try to keep answers under 50 words.

### Context:
{context_str}

### Question:
{query}

### Answer:
"""

    return ollama_generate(prompt, model=model)


# ---------------------------
# 7. Example Usage
# ---------------------------
if __name__ == "__main__":
    raw_text = load_pdf("data/dont_believe_EYT.pdf")
    chunks = chunk_text(raw_text)
    collection = build_vector_store(chunks)

    query = "After the man got distracted by birds singing, where did he go that was calm?"
    answer = rag_answer(query, collection, top_k=2)
    print("\nAnswer:", answer)