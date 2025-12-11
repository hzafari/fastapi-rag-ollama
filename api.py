# api.py
from fastapi import FastAPI
from pydantic import BaseModel
from rag_server import load_pdf, chunk_text, build_vector_store, rag_answer


# ---- Build vector DB on startup ----
raw_text = load_pdf("data/dont_believe_EYT.pdf")
chunks = chunk_text(raw_text)
collection = build_vector_store(chunks)

app = FastAPI()


class QueryRequest(BaseModel):
    query: str
    top_k: int = 3
    model: str = "tinyllama"


@app.post("/rag")
def rag_endpoint(data: QueryRequest):
    answer = rag_answer(
        data.query,
        collection=collection,
        top_k=data.top_k,
        model=data.model
    )
    return {"answer": answer}