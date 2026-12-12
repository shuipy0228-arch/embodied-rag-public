from fastapi import FastAPI
from pydantic import BaseModel, Field
from .demo import build_demo

app = FastAPI(title="Embodied RAG · offline example")
index = build_demo()


class Query(BaseModel):
    query: str = Field(min_length=1, max_length=512)
    k: int = Field(default=3, ge=1, le=20)


@app.get("/health")
def health():
    return {"documents": len(index.docs)}


@app.post("/retrieve")
def retrieve(q: Query):
    return {"hits": index.search(q.query, q.k)}


@app.post("/answer")
def answer(q: Query):
    return index.answer(q.query, q.k)
