import os
import re
import sys
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "lyrics_chroma_db"
COLLECTION_NAME = "song_lyrics"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "unknown"


def get_full_song_lyrics(collection, title: str, artist: str) -> str:
    result = collection.get(
        where={
            "$and": [
                {"title": {"$eq": title}},
                {"artist": {"$eq": artist}},
            ]
        },
        include=["documents", "metadatas"],
    )

    documents = result.get("documents") or []
    metadatas = result.get("metadatas") or []
    if not documents or not metadatas:
        return ""

    ordered_chunks = []
    for doc, meta in zip(documents, metadatas):
        chunk_index = 0
        if isinstance(meta, dict):
            try:
                chunk_index = int(meta.get("chunk_index", 0))
            except Exception:
                chunk_index = 0
        ordered_chunks.append((chunk_index, str(doc).strip()))

    ordered_chunks.sort(key=lambda item: item[0])
    merged_lines = []
    seen = set()
    for _, chunk in ordered_chunks:
        for line in chunk.splitlines():
            clean_line = line.strip()
            if not clean_line:
                continue
            key = clean_line.casefold()
            if key in seen:
                continue
            seen.add(key)
            merged_lines.append(clean_line)

    return "\n".join(merged_lines)


def match_lyrics(transcription: str):
    if not transcription.strip():
        print("Empty transcription, cannot search database.")
        return

    collection = get_collection()
    if collection.count() == 0:
        print("Database is empty. Please run push_to_chroma_db.py first.")
        return

    print("\n--- Searching Vector Database ---")
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    query_embedding = embedder.encode([transcription], normalize_embeddings=True)[0]
    if hasattr(query_embedding, "tolist"):
        query_embedding = query_embedding.tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=1,
        include=["metadatas", "documents", "distances"]
    )

    if not results or not results["documents"] or not results["documents"][0]:
        print("No matches found.")
        return

    best_match_meta = results["metadatas"][0][0]
    distance = results["distances"][0][0]
    
    title = best_match_meta.get("title", "Unknown")
    artist = best_match_meta.get("artist", "Unknown")
    full_lyrics = get_full_song_lyrics(collection, title, artist)

    print("\n=== MATCH RESULT ===")
    print(f"Song   : {title}")
    print(f"Artist : {artist}")
    print(f"Score  : {1 - distance:.2f}")

    print("\n=== FULL LYRICS ===")
    if full_lyrics:
        print(full_lyrics)
    else:
        print("No full lyrics could be reconstructed from Chroma chunks.")
