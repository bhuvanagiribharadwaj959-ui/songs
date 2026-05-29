import os
import re
import sys
import json
from pathlib import Path

import chromadb
import lameenc
import lyricsgenius
import miniaudio
import numpy as np
import torch
import whisper
from peft import PeftModel
from sentence_transformers import SentenceTransformer
from transformers import WhisperForConditionalGeneration, WhisperProcessor

# ---------------- CONFIG AND PATHS ----------------
BASE_DIR = Path(__file__).resolve().parent
SONG_LIST_PATH = BASE_DIR / "song_list.txt"
CHROMA_DIR = BASE_DIR / "lyrics_chroma_db"
COLLECTION_NAME = "song_lyrics"
RECORDING_PATH = BASE_DIR / "recorded_humming.mp3"
DECODER_DIR = BASE_DIR / "decoder"
ENCODER_DECODER_DIR = BASE_DIR / "encoder_decoder"
DALI_METADATA_PATH = BASE_DIR / "dali_v1_metadata.json"
BASE_MODEL_NAME = "openai/whisper-base"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
LANGUAGE = "en"
CHUNK_SAMPLES = 30 * 16000
STATE_PATH = BASE_DIR / "push_to_chroma_db_state.json"

# ---------------- 1. AUDIO RECORDING ----------------
def record_audio(output_path: Path):
    audio_buffer = bytearray()
    
    def capture_callback():
        while True:
            data = yield
            audio_buffer.extend(data)
            
    device = miniaudio.CaptureDevice(
        sample_rate=16000, 
        nchannels=1, 
        input_format=miniaudio.SampleFormat.SIGNED16
    )
    
    generator = capture_callback()
    next(generator)
    
    print("🎤 Recording started. Please sing or hum!")
    print("🛑 Press Enter to stop recording...", end="", flush=True)
    
    device.start(generator)
    input()  # Wait for user to press Enter
    device.stop()
    
    print("\nRecording stopped. Encoding to MP3...")
    
    encoder = lameenc.Encoder()
    encoder.set_bit_rate(128)
    encoder.set_in_sample_rate(16000)
    encoder.set_channels(1)
    encoder.set_quality(2)
    
    mp3_data = encoder.encode(bytes(audio_buffer))
    mp3_data += encoder.flush()
    
    with open(output_path, "wb") as f:
        f.write(mp3_data)
        
    print(f"Saved recording to {output_path}")

# ---------------- 2. WHISPER TRANSCRIPTION ----------------
def load_audio_file(audio_path: str) -> np.ndarray:
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    decoded = miniaudio.decode_file(str(path))
    audio = np.asarray(decoded.samples, dtype=np.float32) / 32768.0

    if decoded.nchannels > 1:
        audio = audio.reshape(-1, decoded.nchannels).mean(axis=1)

    if decoded.sample_rate != 16000:
        duration = audio.shape[0] / float(decoded.sample_rate)
        source_times = np.linspace(0.0, duration, num=audio.shape[0], endpoint=False)
        target_length = max(1, int(round(duration * 16000)))
        target_times = np.linspace(0.0, duration, num=target_length, endpoint=False)
        audio = np.interp(target_times, source_times, audio).astype(np.float32)

    return audio.astype(np.float32)

def load_transcription_model(device: str | None = None):
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    adapter_dir = resolve_adapter_dir()
    processor = WhisperProcessor.from_pretrained(str(adapter_dir))
    base_model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL_NAME)
    base_model.config.forced_decoder_ids = processor.tokenizer.get_decoder_prompt_ids(
        language=LANGUAGE,
        task="transcribe",
    )
    base_model.config.suppress_tokens = []
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.to(device)
    model.eval()
    return model, processor, device

def transcribe_file(model, processor, device: str, media_path: str) -> str:
    audio = load_audio_file(media_path)
    if audio.size == 0:
        raise ValueError(f"No audio could be decoded from: {media_path}")

    chunks = []
    for start in range(0, len(audio), CHUNK_SAMPLES):
        chunk = audio[start : start + CHUNK_SAMPLES]
        if chunk.size == 0:
            continue

        chunk = whisper.pad_or_trim(chunk, length=CHUNK_SAMPLES)
        input_features = processor.feature_extractor(
            chunk,
            sampling_rate=16000,
            return_tensors="pt",
        ).input_features.to(device)

        with torch.no_grad():
            generated_ids = model.generate(input_features=input_features)

        text = processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        if text:
            chunks.append(text)

    return " ".join(chunks).strip()

# ---------------- 3. VECTOR DB AND LYRIC MATCHING ----------------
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


def resolve_adapter_dir() -> Path:
    for candidate in (ENCODER_DECODER_DIR, DECODER_DIR):
        if (candidate / "preprocessor_config.json").exists() and (candidate / "tokenizer_config.json").exists():
            return candidate
    if ENCODER_DECODER_DIR.exists():
        return ENCODER_DECODER_DIR
    return DECODER_DIR


def load_push_state() -> int | None:
    if not STATE_PATH.exists():
        return None
    try:
        data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None
    next_index = data.get("next_index")
    return next_index if isinstance(next_index, int) else None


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

    ordered_chunks: list[tuple[int, str]] = []
    for doc, meta in zip(documents, metadatas):
        chunk_index = 0
        if isinstance(meta, dict):
            try:
                chunk_index = int(meta.get("chunk_index", 0))
            except Exception:
                chunk_index = 0
        ordered_chunks.append((chunk_index, str(doc).strip()))

    ordered_chunks.sort(key=lambda item: item[0])
    merged_lines: list[str] = []
    seen: set[str] = set()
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




def parse_song_line(line: str) -> tuple[str, str] | None:
    cleaned = line.strip()
    if not cleaned:
        return None
    for separator in (" – ", " — ", " - "):
        if separator in cleaned:
            title, artist = cleaned.split(separator, 1)
            return title.strip(), artist.strip()
    return None

def get_genius_client() -> lyricsgenius.Genius:
    return lyricsgenius.Genius(
        load_genius_api_key(),
        skip_non_songs=True,
        remove_section_headers=True,
        timeout=20,
        retries=2,
    )

def clean_lyrics(raw_lyrics: str) -> str:
    cleaned_lines = []
    for line in raw_lyrics.splitlines():
        stripped = line.strip()
        if not stripped: continue
        lowered = stripped.lower()
        if lowered in {"lyrics", "embed"}: continue
        if lowered.startswith("you might also like"): continue
        if re.fullmatch(r"\d+embed", lowered): continue
        if lowered.startswith("contributors"): continue
        if stripped.startswith("[") and stripped.endswith("]"): continue
        cleaned_lines.append(stripped)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned_lines)).strip()

def chunk_lyrics(lyrics: str, max_lines: int = 8, overlap: int = 2) -> list[str]:
    lines = [line.strip() for line in lyrics.splitlines() if line.strip()]
    if not lines: return []
    chunks = []
    step = max(1, max_lines - overlap)
    for start in range(0, len(lines), step):
        block = lines[start : start + max_lines]
        if block:
            chunks.append("\n".join(block))
    return chunks

def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "unknown"

def build_lyrics_database() -> None:
    if not SONG_LIST_PATH.exists():
        print(f"Missing {SONG_LIST_PATH}, can't fetch lyrics.")
        return
        
    songs = []
    for line in SONG_LIST_PATH.read_text(encoding="utf-8").splitlines():
        parsed = parse_song_line(line)
        if parsed: songs.append(parsed)
        
    if not songs:
        print("No songs found to index.")
        return

    collection = get_collection()
    existing_count = collection.count()
    if existing_count > 0:
        print(f"Database already has {existing_count} chunks. Skipping fetch.")
        return

    try:
        genius = get_genius_client()
    except Exception as e:
        print(f"Failed to init Genius client: {e}")
        return

    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    documents, ids, metadatas = [], [], []

    print("Fetching lyrics from Genius API...")
    for title, artist in songs:
        print(f"   Fetching {title} — {artist}")
        try:
            song = genius.search_song(title, artist)
            if song and hasattr(song, "lyrics"):
                lyrics = clean_lyrics(song.lyrics)
                chunks = chunk_lyrics(lyrics)
                for index, chunk in enumerate(chunks):
                    documents.append(chunk)
                    ids.append(f"{slugify(title)}::{slugify(artist)}::{index}")
                    metadatas.append({"title": title, "artist": artist, "chunk_index": index})
        except Exception as exc:
            print(f"   Failed {title}: {exc}")

    if not documents:
        print("No lyrics successfully fetched/indexed. Proceeding with caution.")
        return

    print("Embedding and storing in ChromaDB...")
    embeddings = embedder.encode(documents, normalize_embeddings=True, show_progress_bar=False)
    if isinstance(embeddings, np.ndarray):
        embeddings = embeddings.tolist()
    else:
        embeddings = [list(vector) for vector in embeddings]
        
    collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
    print(f"Stored {len(documents)} lyric chunks in database.")

def match_lyrics(transcription: str):
    if not transcription.strip():
        print("Empty transcription, cannot search database.")
        return

    collection = get_collection()
    if collection.count() == 0:
        checkpoint = load_push_state()
        if checkpoint is not None and checkpoint > 0:
            print(
                f"Database is still empty after a push checkpoint at index {checkpoint}. "
                "Your Genius API key is likely invalid, so no songs were stored. "
                "Fix the token and rerun push_to_chroma_db.py --reset-checkpoint --limit 10."
            )
        else:
            print("Database is empty. Please run push_to_chroma_db.py first.")
        return

    print("\n--- Searching Vector Database ---")
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    query_embedding = embedder.encode([transcription], normalize_embeddings=True)[0]
    if isinstance(query_embedding, np.ndarray):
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


# ---------------- MAIN EXECUTION ----------------
def main():
    print("=== System Initialization ===")

    collection = get_collection()
    if collection.count() == 0:
        checkpoint = load_push_state()
        if checkpoint is not None and checkpoint > 0:
            print(
                f"No songs are stored in ChromaDB yet, but the push script checkpoint is at {checkpoint}. "
                "This usually means the Genius token failed and nothing was written. "
                "Fix the token and rerun push_to_chroma_db.py --reset-checkpoint --limit 10."
            )
        else:
            print("No songs in ChromaDB. Run push_to_chroma_db.py first, then run main.py.")
        return
    
    # 2. Load the Decoder Model
    print("\nLoading Whisper model & decoder adapter...")
    model, processor, device = load_transcription_model()
    
    # 3. Handle Audio Capture
    print("\n=== Interactive Audio Capture ===")
    record_audio(RECORDING_PATH)
    
    # 4. Transcribe user input
    print("\nTranscribing Audio Input...")
    transcription = transcribe_file(model, processor, device, str(RECORDING_PATH))
    print(f"\n[Transcription]: \"{transcription}\"")
    
    # 5. Search & Match
    match_lyrics(transcription)

if __name__ == "__main__":
    main()
