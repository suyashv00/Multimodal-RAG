"""
Multimodal Embedding Functions using Gemini Embedding 2 Model.

Supports embedding of text, images, audio, video, and PDF documents
using Google's first natively multimodal embedding model.

Constraints:
- Text: up to 8192 input tokens
- Images: PNG/JPEG (up to 6 per request)
- Video: MP4/MOV (up to 120 seconds)
- Audio: native ingestion (MP3, WAV, etc.)
- PDF: up to 6 pages
"""

import os
import time
import mimetypes
import numpy as np
from google import genai
from google.genai import types

MODEL = "gemini-embedding-2-preview"

# --- Supported file extensions per modality ---
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".ogg", ".flac"}
VIDEO_EXTENSIONS = {".mp4", ".mov"}
PDF_EXTENSIONS = {".pdf"}
TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".json"}

MIME_MAP = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".pdf": "application/pdf",
}


def get_client(api_key: str) -> genai.Client:
    """Initialize and return a Gemini API client."""
    return genai.Client(api_key=api_key)


def detect_modality(file_path: str) -> str:
    """Detect the modality of a file based on its extension."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext in IMAGE_EXTENSIONS:
        return "image"
    elif ext in AUDIO_EXTENSIONS:
        return "audio"
    elif ext in VIDEO_EXTENSIONS:
        return "video"
    elif ext in PDF_EXTENSIONS:
        return "pdf"
    elif ext in TEXT_EXTENSIONS:
        return "text"
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def get_mime_type(file_path: str) -> str:
    """Get MIME type for a file."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext in MIME_MAP:
        return MIME_MAP[ext]
    mime, _ = mimetypes.guess_type(file_path)
    return mime or "application/octet-stream"


def embed_text(client: genai.Client, text_path: str) -> np.ndarray:
    """Embed a text file. Supports up to 8192 input tokens."""
    with open(text_path, "r", encoding="utf-8") as f:
        text_data = f.read()
    result = client.models.embed_content(
        model=MODEL,
        contents=text_data,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
    )
    return np.array(result.embeddings[0].values)


def embed_image(client: genai.Client, image_path: str) -> np.ndarray:
    """Embed an image file. Supports PNG and JPEG formats."""
    mime_type = get_mime_type(image_path)
    with open(image_path, "rb") as f:
        image_bytes = f.read()
    result = client.models.embed_content(
        model=MODEL,
        contents=[types.Part.from_bytes(data=image_bytes, mime_type=mime_type)],
    )
    return np.array(result.embeddings[0].values)


def embed_audio(client: genai.Client, audio_path: str) -> np.ndarray:
    """Embed an audio file. Natively ingests audio without transcription."""
    mime_type = get_mime_type(audio_path)
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()
    result = client.models.embed_content(
        model=MODEL,
        contents=[types.Part.from_bytes(data=audio_bytes, mime_type=mime_type)],
    )
    return np.array(result.embeddings[0].values)


def embed_video(client: genai.Client, video_path: str) -> np.ndarray:
    """Embed a video file. Supports up to 120 seconds, MP4/MOV formats."""
    mime_type = get_mime_type(video_path)
    with open(video_path, "rb") as f:
        video_bytes = f.read()
    result = client.models.embed_content(
        model=MODEL,
        contents=[types.Part.from_bytes(data=video_bytes, mime_type=mime_type)],
    )
    return np.array(result.embeddings[0].values)


def embed_pdf(client: genai.Client, pdf_path: str) -> np.ndarray:
    """Embed a PDF document. Supports up to 6 pages."""
    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()
    result = client.models.embed_content(
        model=MODEL,
        contents=[types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf")],
    )
    return np.array(result.embeddings[0].values)


def embed_query_text(client: genai.Client, query: str) -> np.ndarray:
    """Embed a text query string for retrieval."""
    result = client.models.embed_content(
        model=MODEL,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    return np.array(result.embeddings[0].values)


def embed_query_image(client: genai.Client, image_path: str) -> np.ndarray:
    """Embed an image as a query (for image-to-image search)."""
    return embed_image(client, image_path)


def embed_query_audio(client: genai.Client, audio_path: str) -> np.ndarray:
    """Embed an audio file as a query."""
    return embed_audio(client, audio_path)


def embed_file(client: genai.Client, file_path: str, rate_limit: float = 1.0) -> tuple[np.ndarray, str]:
    """
    Auto-detect modality and embed a file.

    Returns:
        tuple of (embedding_vector, modality_string)
    """
    modality = detect_modality(file_path)

    embed_fn = {
        "text": embed_text,
        "image": embed_image,
        "audio": embed_audio,
        "video": embed_video,
        "pdf": embed_pdf,
    }

    embedding = embed_fn[modality](client, file_path)

    if rate_limit > 0:
        time.sleep(rate_limit)

    return embedding, modality


def get_supported_extensions() -> set:
    """Return all supported file extensions."""
    return IMAGE_EXTENSIONS | AUDIO_EXTENSIONS | VIDEO_EXTENSIONS | PDF_EXTENSIONS | TEXT_EXTENSIONS


MODALITY_ICONS = {
    "text": "📝",
    "image": "🖼️",
    "audio": "🔊",
    "video": "🎥",
    "pdf": "📄",
}
