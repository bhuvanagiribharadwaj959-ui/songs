# CLAP (Contrastive Language-Audio Pretraining) - Song Matcher

This project allows you to record a short hum or audio snippet and find the matching song by searching through a ChromaDB database populated with lyrics fetched from the Genius API.

## Features
- **Audio Recording**: Capture audio snippets directly from your microphone.
- **Transcription**: Convert recorded audio/humming into text using Whisper.
- **Lyric Search**: Query a vector database (ChromaDB) to find the best song match based on lyrics.
- **Data Import**: Tools to import song lists from DALI metadata.

## Prerequisites
- Python 3.8+
- [Genius API Key](https://genius.com/api-clients)
- FFmpeg (required for audio processing)

## Step-by-Step Setup

### 1. Clone the Repository
```bash
git clone https://github.com/bhuvanagiribharadwaj959-ui/songs.git
cd songs
```

### 2. Install Dependencies
Install the required Python packages:
```bash
pip install -r r.txt
```

### 3. Configure API Credentials
Create a `.env` file in the root directory and add your Genius API key:
```env
GENIUS_API_KEY=your_genius_token_here
```

### 4. Prepare Song Metadata (Optional)
If you have the `dali_v1_metadata.json` file, you can generate a `song_list.txt`:
```bash
curl -o dali_v1_metadata.json https://raw.githubusercontent.com/gabolsgabs/DALI/master/code/DALI/files/dali_v1_metadata.json
python import_dali_song_list.py
```

### 5. Populate ChromaDB
Fetch lyrics from Genius and store them in the vector database:
```bash
python push_to_chroma_db.py --limit 100
```
*Note: Adjust the `--limit` as needed.*

### 6. Run the Application
Start the interactive application to hum/sing and find matches:
```bash
python main.py
```

---

## File Overview
- `main.py`: Interactive entrypoint for recording and matching.
- `push_to_chroma_db.py`: Fetches lyrics and creates the vector database.
- `import_dali_song_list.py`: Helper script to process DALI metadata.
- `song_lyrics_matcher.py`: Core logic for searching ChromaDB.


