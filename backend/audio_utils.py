import os
import uuid
import tempfile
from pathlib import Path

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".webm"}
MAX_FILE_SIZE_MB = 50  # 2-min MP3 at 320 kbps ≈ 5 MB; 50 MB is very generous


def validate_audio_file(filename: str, size_bytes: int) -> None:
    """Raise ValueError for unsupported format or oversized file."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )
    if size_bytes > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise ValueError(
            f"File too large ({size_bytes // (1024*1024)} MB). Maximum: {MAX_FILE_SIZE_MB} MB"
        )


def make_temp_path(suffix: str = ".wav") -> str:
    """Return a unique path inside the system temp dir."""
    return os.path.join(
        tempfile.gettempdir(),
        f"telugu_asr_{uuid.uuid4().hex}{suffix}",
    )
