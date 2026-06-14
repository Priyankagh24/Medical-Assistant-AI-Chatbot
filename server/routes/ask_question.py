from fastapi import APIRouter, Form
from fastapi.responses import JSONResponse
from modules.llm import get_llm_chain
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pinecone import Pinecone
from typing import List
from logger import logger
from dotenv import load_dotenv
import requests
import os

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

router = APIRouter()


class SimpleRetriever(BaseRetriever):
    docs: List[Document] = []

    def _get_relevant_documents(self, query: str) -> List[Document]:
        return self.docs

    async def _aget_relevant_documents(self, query: str) -> List[Document]:
        return self.docs


def embed_query_rest(text: str) -> list:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent?key={GOOGLE_API_KEY}"
    payload= {
    "model": "models/gemini-embedding-001",  # ✅ changed
    "content": {"parts": [{"text": text}]},
    "taskType": "RETRIEVAL_QUERY"
}
    response = requests.post(url, json=payload)
    if response.status_code != 200:
        raise Exception(f"Embedding error: {response.status_code} - {response.text}")
    return response.json()["embedding"]["values"]


@router.post("/ask/")
async def ask_question(question: str = Form(...)):
    try:
        logger.info(f"user query: {question}")

        pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
        index = pc.Index(os.environ.get("PINECONE_INDEX_NAME", "medicalindex"))

        embedded_query = embed_query_rest(question)
        res = index.query(vector=embedded_query, top_k=10, include_metadata=True)

        docs = [
            Document(
                page_content=match["metadata"].get("text", ""),
                metadata=match["metadata"]
            )
            for match in res["matches"]
        ]

        retriever = SimpleRetriever(docs=docs)
        chain = get_llm_chain(retriever)
        answer = chain.invoke(question)

        logger.info("query successful")
        return {"answer": answer}

    except Exception as e:
        logger.exception("Error processing question")
        return JSONResponse(status_code=500, content={"error": str(e)})