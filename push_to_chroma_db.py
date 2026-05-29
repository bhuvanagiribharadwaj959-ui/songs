from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import chromadb
import lyricsgenius
import numpy as np
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent
SONG_LIST_PATH = BASE_DIR / "song_list.txt"
CHROMA_DIR = BASE_DIR / "lyrics_chroma_db"
COLLECTION_NAME = "song_lyrics"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
STATE_PATH = BASE_DIR / "push_to_chroma_db_state.json"
DEFAULT_BATCH_SIZE = 10


def load_env_value(*names: str) -> str | None:
    env_path = BASE_DIR / ".env"
    if env_path.exists():
        wanted_names = {name.lower() for name in names}
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip().lower()
            value = value.strip().strip('"').strip("'")
            if key in wanted_names and value:
                return value

    for name in names:
        value = os.getenv(name)
        if value:
            return value

    return None


def load_genius_api_key() -> str:
    api_key = load_env_value("genius_api", "GENIUS_API_KEY")
    if not api_key:
        raise RuntimeError("Missing Genius API key. Set genius_api or GENIUS_API_KEY in .env.")
    return api_key


def parse_song_line(line: str) -> tuple[str, str] | None:
    cleaned = line.strip()
    if not cleaned:
        return None

    for separator in (" – ", " — ", " - "):
        if separator in cleaned:
            title, artist = cleaned.split(separator, 1)
            title = title.strip()
            artist = artist.strip()
            if title and artist:
                return title, artist

    return None


def load_song_list() -> list[tuple[str, str]]:
    if not SONG_LIST_PATH.exists():
        raise FileNotFoundError(f"Missing song list: {SONG_LIST_PATH}")

    songs: list[tuple[str, str]] = []
    for line in SONG_LIST_PATH.read_text(encoding="utf-8").splitlines():
        parsed = parse_song_line(line)
        if parsed:
            songs.append(parsed)

    return songs


def load_state() -> dict[str, int]:
    if not STATE_PATH.exists():
        return {"next_index": 0}

    try:
        data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"next_index": 0}

    next_index = data.get("next_index", 0)
    if not isinstance(next_index, int) or next_index < 0:
        next_index = 0

    return {"next_index": next_index}


def save_state(next_index: int) -> None:
    STATE_PATH.write_text(json.dumps({"next_index": next_index}, indent=2), encoding="utf-8")


def clean_lyrics(raw_lyrics: str) -> str:
    cleaned_lines: list[str] = []
    for line in raw_lyrics.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        lowered = stripped.lower()
        if lowered in {"lyrics", "embed"}:
            continue
        if lowered.startswith("you might also like"):
            continue
        if re.fullmatch(r"\d+embed", lowered):
            continue
        if lowered.startswith("contributors"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            continue
        cleaned_lines.append(stripped)

    return re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned_lines)).strip()


def chunk_lyrics(lyrics: str, max_lines: int = 8, overlap: int = 2) -> list[str]:
    lines = [line.strip() for line in lyrics.splitlines() if line.strip()]
    if not lines:
        return []

    chunks: list[str] = []
    step = max(1, max_lines - overlap)
    for start in range(0, len(lines), step):
        block = lines[start : start + max_lines]
        if block:
            chunks.append("\n".join(block))

    return chunks


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "unknown"


def get_genius_client() -> lyricsgenius.Genius:
    return lyricsgenius.Genius(
        load_genius_api_key(),
        skip_non_songs=True,
        remove_section_headers=True,
        timeout=20,
        retries=2,
    )


def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})


def song_exists(collection, title: str, artist: str) -> bool:
    result = collection.get(
        where={
            "$and": [
                {"title": {"$eq": title}},
                {"artist": {"$eq": artist}},
            ]
        },
        limit=1,
        include=[],
    )
    return bool(result.get("ids"))


def is_genius_auth_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return "401" in message and "invalid_token" in message or "expired, revoked, malformed or invalid" in message


def sync_song_list_to_chroma(batch_size: int = DEFAULT_BATCH_SIZE) -> tuple[int, int, int]:
    songs = load_song_list()
    if not songs:
        print("No songs found in song_list.txt.")
        return 0, 0, 0

    collection = get_collection()
    genius = get_genius_client()
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    state = load_state()
    start_index = min(state.get("next_index", 0), len(songs))

    songs_added = 0
    chunks_added = 0
    processed = 0

    for index in range(start_index, len(songs)):
        if batch_size > 0 and processed >= batch_size:
            break

        title, artist = songs[index]
        if song_exists(collection, title, artist):
            print(f"Skipping existing song: {title} - {artist}")
            save_state(index + 1)
            processed += 1
            continue

        print(f"Fetching and indexing: {title} - {artist}")
        try:
            song = genius.search_song(title, artist)
        except Exception as exc:
            if is_genius_auth_error(exc):
                print("Genius authentication failed. Your GENIUS_API_KEY / genius_api token is invalid or expired.")
                print("Fix the token, then rerun push_to_chroma_db.py --reset-checkpoint --limit 10.")
                return songs_added, chunks_added, start_index
            print(f"  Failed to fetch {title} - {artist}: {exc}")
            save_state(index + 1)
            processed += 1
            continue

        if song is None or not getattr(song, "lyrics", None):
            print(f"  No lyrics found for {title} - {artist}")
            save_state(index + 1)
            processed += 1
            continue

        lyrics = clean_lyrics(song.lyrics)
        chunks = chunk_lyrics(lyrics)
        if not chunks:
            print(f"  Empty lyrics after cleaning for {title} - {artist}")
            save_state(index + 1)
            processed += 1
            continue

        ids = [f"{slugify(title)}::{slugify(artist)}::{idx}" for idx in range(len(chunks))]
        metadatas = [{"title": title, "artist": artist, "chunk_index": idx} for idx in range(len(chunks))]
        embeddings = embedder.encode(chunks, normalize_embeddings=True, show_progress_bar=False)
        if isinstance(embeddings, np.ndarray):
            embeddings = embeddings.tolist()
        else:
            embeddings = [list(vector) for vector in embeddings]

        collection.add(
            ids=ids,
            documents=chunks,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        songs_added += 1
        chunks_added += len(chunks)
        processed += 1
        save_state(index + 1)

    next_index = min(start_index + processed, len(songs))
    save_state(next_index)
    print(
        f"Sync complete. Added {songs_added} new songs and {chunks_added} lyric chunks. "
        f"Checkpoint saved at song index {next_index}."
    )
    return songs_added, chunks_added, next_index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Push new songs from song_list.txt into ChromaDB.")
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Maximum number of songs to process this run. Use 0 or a negative number for all remaining songs.",
    )
    parser.add_argument(
        "--reset-checkpoint",
        action="store_true",
        help="Ignore the saved checkpoint and start from the beginning of song_list.txt.",
    )
    args = parser.parse_args()

    if args.reset_checkpoint and STATE_PATH.exists():
        STATE_PATH.unlink()

    sync_song_list_to_chroma(batch_size=args.limit)
