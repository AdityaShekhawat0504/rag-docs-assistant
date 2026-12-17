"""Embedding model + Chroma vector store, shared by ingest, query and eval.

Both are cached per process: loading the embedding model takes seconds, so it must
not be reloaded for every question.
"""
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from rag import config


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    # normalize_embeddings=True -> cosine similarity behaves well in Chroma
    return HuggingFaceEmbeddings(
        model_name=config.EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def get_store() -> Chroma:
    return Chroma(
        collection_name=config.COLLECTION,
        embedding_function=get_embeddings(),
        persist_directory=config.DB_DIR,
    )
