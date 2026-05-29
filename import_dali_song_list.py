from __future__ import annotations

import argparse
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
SONG_LIST_PATH = BASE_DIR / "song_list.txt"
DEFAULT_DALI_METADATA_PATH = BASE_DIR / "dali_v1_metadata.json"


def normalize_song_pair(entry: dict[str, object]) -> tuple[str, str] | None:
    title = str(entry.get("title", "")).strip()
    artist = str(entry.get("artist", "")).strip()
    if title and artist:
        return title, artist

    name_value = str(entry.get("name", "")).strip()
    if not name_value:
        return None

    for sep in (" - ", " – ", " — "):
        if sep in name_value:
            left, right = [part.strip() for part in name_value.split(sep, 1)]
            if left and right:
                return right, left

    return name_value, "Unknown"


def load_dali_metadata(metadata_path: Path) -> dict[str, dict[str, object]]:
    with metadata_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, dict):
        raise RuntimeError("Expected DALI metadata JSON to be an object mapping song ids to records")

    return data


def import_dali_songs(metadata_path: Path, output_path: Path) -> tuple[int, int]:
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing DALI metadata file: {metadata_path}")

    metadata = load_dali_metadata(metadata_path)

    existing_lines: set[str] = set()
    if output_path.exists():
        existing_lines = {
            line.strip() for line in output_path.read_text(encoding="utf-8").splitlines() if line.strip()
        }

    added = 0
    total_valid = 0
    for entry in metadata.values():
        if not isinstance(entry, dict):
            continue

        normalized = normalize_song_pair(entry)
        if not normalized:
            continue
        title, artist = normalized
        line = f"{title} - {artist}"
        total_valid += 1
        if line not in existing_lines:
            existing_lines.add(line)
            added += 1

    sorted_lines = sorted(existing_lines, key=lambda s: s.lower())
    output_path.write_text("\n".join(sorted_lines) + "\n", encoding="utf-8")
    return added, total_valid


def resolve_dali_metadata_path(user_path: str | None) -> Path:
    if user_path:
        candidate = Path(user_path).expanduser().resolve()
        if candidate.is_dir():
            json_candidate = candidate / "dali_v1_metadata.json"
            if json_candidate.exists():
                return json_candidate
            return candidate / "info" / "DALI_DATA_INFO.gz"
        return candidate
    if DEFAULT_DALI_METADATA_PATH.exists():
        return DEFAULT_DALI_METADATA_PATH
    return BASE_DIR / "dali_data" / "info" / "DALI_DATA_INFO.gz"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import DALI song names into song_list.txt in 'title - artist' format."
    )
    parser.add_argument(
        "--dali-metadata",
        default=None,
        help="Path to dali_v1_metadata.json or a folder containing it",
    )
    parser.add_argument(
        "--output",
        default=str(SONG_LIST_PATH),
        help="Output song list path (default: song_list.txt)",
    )
    args = parser.parse_args()

    dali_info_path = resolve_dali_metadata_path(args.dali_metadata)
    output_path = Path(args.output).expanduser().resolve()

    try:
        added, total_valid = import_dali_songs(dali_info_path, output_path)
    except FileNotFoundError:
        print(f"Missing DALI metadata file: {dali_info_path}")
        print("Point --dali-metadata to dali_v1_metadata.json or place it in the project root.")
        return
    except Exception as exc:
        print(f"Failed to import DALI songs: {exc}")
        return

    print(f"Processed {total_valid} DALI songs. Added {added} new entries to {output_path}.")


if __name__ == "__main__":
    main()
