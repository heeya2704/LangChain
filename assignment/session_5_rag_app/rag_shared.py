"""Shared embedding, ChromaDB, and RAG chain helpers for Session 5."""

import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

BASE_DIR = Path(__file__).resolve().parent
PROSPECTUS_PATH = BASE_DIR / "coaching_prospectus.txt"
CHROMA_DIR = BASE_DIR / "chroma_store"
COLLECTION_NAME = "prospectus_chunks"

_local_embedder = None


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Embed texts using Gemini API free tier, Ollama embedding model, or local
    SentenceTransformer ('all-MiniLM-L6-v2') fallback when neither API/Ollama is configured.
    The exact same function is used for both ingestion and retrieval queries.
    """
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    if (provider == "gemini" or (not provider and gemini_key)) and gemini_key:
        from google import genai

        client = genai.Client(api_key=gemini_key)
        embed_model = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
        result = client.models.embed_content(model=embed_model, contents=texts)
        return [list(e.values) for e in result.embeddings]

    if provider == "ollama":
        import requests

        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        embed_model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        vectors = []
        for t in texts:
            resp = requests.post(
                f"{base_url}/api/embeddings",
                json={"model": embed_model, "prompt": t},
                timeout=60,
            )
            resp.raise_for_status()
            vectors.append(resp.json()["embedding"])
        return vectors

    global _local_embedder
    if _local_embedder is None:
        from sentence_transformers import SentenceTransformer

        _local_embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _local_embedder.encode(texts, normalize_embeddings=True).tolist()


def get_prospectus_collection():
    """Return persistent ChromaDB collection 'prospectus_chunks' inside chroma_store/."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def get_chat_model():
    """Return a zero-temperature LangChain chat model reading keys from env vars."""
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    if (provider == "gemini" or (not provider and gemini_key)) and gemini_key:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            google_api_key=gemini_key,
            temperature=0.0,
        )

    if groq_key:
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            api_key=groq_key,
            temperature=0.0,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/") + "/v1",
        api_key="ollama",
        temperature=0.0,
    )


def retrieve_top_k(question: str, collection=None, k: int = 3) -> dict:
    """Query 'prospectus_chunks' for top-k matching chunks and return ids, documents, distances."""
    col = collection or get_prospectus_collection()
    q_emb = embed_texts([question])
    res = col.query(
        query_embeddings=q_emb,
        n_results=k,
        include=["documents", "distances"],
    )
    return {
        "ids": res["ids"][0],
        "documents": res["documents"][0],
        "distances": [round(float(d), 4) for d in res["distances"][0]],
    }


def build_rag_chain():
    """Build an LCEL RAG generation chain with strict grounding fallback."""
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are the official prospectus assistant for Apex Horizon Academy.\n"
            "Answer the user's question using ONLY the retrieved prospectus context below.\n"
            "If the context lacks the answer, say: Please call the office.",
        ),
        (
            "human",
            "Retrieved Context:\n{context}\n\nQuestion: {question}\nAnswer:",
        ),
    ])
    return prompt | get_chat_model() | StrOutputParser()


def ask_prospectus_rag(question: str, collection=None, rag_chain=None, k: int = 3) -> dict:
    """Retrieve top-k prospectus chunks and generate a grounded answer."""
    ret = retrieve_top_k(question, collection=collection, k=k)
    context = "\n\n".join(
        f"[{cid}] {doc}" for cid, doc in zip(ret["ids"], ret["documents"])
    )
    chain = rag_chain or build_rag_chain()
    answer = chain.invoke({"context": context, "question": question}).strip()
    return {
        "question": question,
        "answer": answer,
        "chunk_ids": ret["ids"],
        "chunks": ret["documents"],
        "distances": ret["distances"],
        "context": context,
    }
