"""
RAG Pipeline — Retrieval-Augmented Generation using Gemini.

Combines multimodal vector search with Gemini generation
to answer queries using retrieved multimodal content.
"""

import os
import numpy as np
from google import genai
from google.genai import types
from embeddings import (
    embed_query_text,
    embed_query_image,
    embed_query_audio,
    MODALITY_ICONS,
)
from vector_store import search_vector_db


GENERATION_MODEL = "gemini-2.0-flash"


def retrieve(
    client: genai.Client,
    collection,
    query: str = None,
    query_image_path: str = None,
    query_audio_path: str = None,
    top_k: int = 5,
    modality_filter: str = None,
) -> tuple[list[dict], str]:
    """
    Retrieve relevant documents from the vector DB.

    Supports text, image, and audio queries.

    Returns:
        (search_results, query_type)
    """
    query_type = "text"

    if query_image_path and os.path.exists(query_image_path):
        query_embedding = embed_query_image(client, query_image_path)
        query_type = "image"
    elif query_audio_path and os.path.exists(query_audio_path):
        query_embedding = embed_query_audio(client, query_audio_path)
        query_type = "audio"
    elif query:
        query_embedding = embed_query_text(client, query)
        query_type = "text"
    else:
        return [], "none"

    results = search_vector_db(
        collection,
        query_embedding,
        top_k=top_k,
        modality_filter=modality_filter,
    )

    return results, query_type


def build_context_from_results(results: list[dict]) -> str:
    """Build a text context string from search results for the LLM."""
    context_parts = []

    for r in results:
        icon = r.get("icon", "📁")
        filename = r.get("filename", "unknown")
        modality = r.get("modality", "unknown")
        similarity = r.get("similarity", 0)
        file_path = r.get("file_path", "")

        context_parts.append(
            f"{icon} [{modality.upper()}] {filename} (similarity: {similarity:.4f})"
        )

        # For text files, include actual content preview
        if modality == "text" and file_path and os.path.exists(file_path):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    preview = f.read(500)
                context_parts.append(f"   Content preview: {preview}...")
            except Exception:
                pass

    return "\n".join(context_parts)


def generate_response(
    client: genai.Client,
    query: str,
    results: list[dict],
    query_type: str = "text",
    model: str = GENERATION_MODEL,
) -> str:
    """
    Generate a response using Gemini based on retrieved results.

    For text queries, provides a contextual answer.
    For image/audio queries, describes what was found.
    """
    context = build_context_from_results(results)

    if query_type == "text":
        prompt = f"""You are a multimodal RAG assistant. Based on the retrieved documents below, 
answer the user's query. The documents span multiple modalities (text, images, audio, video, PDFs).

Retrieved Documents:
{context}

User Query: {query}

Provide a helpful, concise answer based on the retrieved content. 
Mention which specific files are most relevant and why.
If the query asks for specific media (e.g., "show me images of..."), 
list the relevant files and explain what they contain."""
    elif query_type == "image":
        prompt = f"""You are a multimodal RAG assistant. The user searched using an image.
The following documents were found to be most similar to the uploaded image:

Retrieved Documents:
{context}

Describe what the search found and explain the relationship between the uploaded image 
and the retrieved results. Which results are most relevant and why?"""
    elif query_type == "audio":
        prompt = f"""You are a multimodal RAG assistant. The user searched using an audio clip.
The following documents were found to be most similar to the uploaded audio:

Retrieved Documents:
{context}

Describe what the search found and explain the relationship between the uploaded audio 
and the retrieved results. Which results are most relevant and why?"""
    else:
        prompt = f"Summarize these search results:\n{context}"

    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
        )
        return response.text
    except Exception as e:
        return f"⚠️ Generation failed: {str(e)}"


def rag_query(
    client: genai.Client,
    collection,
    query: str = None,
    query_image_path: str = None,
    query_audio_path: str = None,
    top_k: int = 5,
    modality_filter: str = None,
    model: str = GENERATION_MODEL,
) -> dict:
    """
    Full RAG pipeline: Retrieve + Generate.

    Returns dict with:
        - results: list of search results
        - query_type: str
        - response: generated text response
        - result_files: dict of files grouped by modality
    """
    results, query_type = retrieve(
        client, collection,
        query=query,
        query_image_path=query_image_path,
        query_audio_path=query_audio_path,
        top_k=top_k,
        modality_filter=modality_filter,
    )

    response = ""
    if results:
        response = generate_response(
            client, query or "Describe the search results",
            results, query_type, model,
        )

    # Group result files by modality
    result_files = {
        "image": [],
        "audio": [],
        "video": [],
        "pdf": [],
        "text": [],
    }
    for r in results:
        modality = r.get("modality", "unknown")
        file_path = r.get("file_path", "")
        if modality in result_files and file_path and os.path.exists(file_path):
            result_files[modality].append({
                "path": file_path,
                "filename": r.get("filename", ""),
                "similarity": r.get("similarity", 0),
            })

    return {
        "results": results,
        "query_type": query_type,
        "response": response,
        "result_files": result_files,
    }
