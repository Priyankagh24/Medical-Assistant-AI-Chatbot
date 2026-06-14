import os
import time
import requests
from pathlib import Path
from dotenv import load_dotenv
from tqdm.auto import tqdm
from pinecone import Pinecone, ServerlessSpec
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENV = "us-east-1"
PINECONE_INDEX_NAME = "medicalindex"

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in environment variables")

UPLOAD_DIR = "./uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)

pc = Pinecone(api_key=PINECONE_API_KEY)
spec = ServerlessSpec(cloud="aws", region=PINECONE_ENV)
existing_indexes = [i["name"] for i in pc.list_indexes()]

if PINECONE_INDEX_NAME not in existing_indexes:
    pc.create_index(
        name=PINECONE_INDEX_NAME,
        dimension=3072,
        metric="dotproduct",
        spec=spec
    )
    while not pc.describe_index(PINECONE_INDEX_NAME).status["ready"]:
        time.sleep(1)

index = pc.Index(PINECONE_INDEX_NAME)


def embed_texts_rest(texts: list) -> list:
    """Embed multiple texts using gemini-embedding-001 via v1beta REST API."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents?key={GOOGLE_API_KEY}"

    requests_payload = {
        "requests": [
            {
                "model": "models/gemini-embedding-001",
                "content": {"parts": [{"text": t}]},
                "taskType": "RETRIEVAL_DOCUMENT"
            }
            for t in texts
        ]
    }

    response = requests.post(url, json=requests_payload)

    if response.status_code != 200:
        raise Exception(f"Embedding API error: {response.status_code} - {response.text}")

    data = response.json()
    return [e["values"] for e in data["embeddings"]]


def embed_query_rest(text: str) -> list:
    """Embed a single query using gemini-embedding-001 via v1beta REST API."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent?key={GOOGLE_API_KEY}"

    payload = {
        "model": "models/gemini-embedding-001",
        "content": {"parts": [{"text": text}]},
        "taskType": "RETRIEVAL_QUERY"
    }

    response = requests.post(url, json=payload)

    if response.status_code != 200:
        raise Exception(f"Embedding API error: {response.status_code} - {response.text}")

    return response.json()["embedding"]["values"]


def load_vectorstore(uploaded_files):
    file_paths = []

    for file in uploaded_files:
        save_path = Path(UPLOAD_DIR) / file.filename
        with open(save_path, "wb") as f:
            f.write(file.file.read())
        file_paths.append(str(save_path))

    for file_path in file_paths:
        loader = PyPDFLoader(file_path)
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_documents(documents)

        texts = [chunk.page_content for chunk in chunks]
        metadatas = [{**chunk.metadata, "text": chunk.page_content} for chunk in chunks]
        ids = [f"{Path(file_path).stem}-{i}" for i in range(len(chunks))]

        print(f"🔍 Embedding {len(texts)} chunks...")

        all_embeddings = []
        for i in range(0, len(texts), 100):
            batch = texts[i:i+100]
            batch_embeddings = embed_texts_rest(batch)
            all_embeddings.extend(batch_embeddings)

        print("📤 Uploading to Pinecone...")
        vectors = list(zip(ids, all_embeddings, metadatas))
        with tqdm(total=len(vectors), desc="Upserting to Pinecone") as progress:
            for i in range(0, len(vectors), 100):
                index.upsert(vectors=vectors[i:i+100])
                progress.update(min(100, len(vectors) - i))

        print(f"✅ Upload complete for {file_path}")
