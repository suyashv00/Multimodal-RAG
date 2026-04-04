"""
Vector Store Management using ChromaDB.

Handles creation, loading, and querying of multimodal vector databases
with support for persistent storage and metadata tracking.
"""

import os
import chromadb
import numpy as np
from embeddings import embed_file, detect_modality, get_supported_extensions, MODALITY_ICONS


def get_chroma_client(db_path: str) -> chromadb.PersistentClient:
    """Get a persistent ChromaDB client."""
    os.makedirs(db_path, exist_ok=True)
    return chromadb.PersistentClient(path=db_path)


def get_or_create_collection(chroma_client: chromadb.PersistentClient, name: str = "multimodal_rag"):
    """Get or create a ChromaDB collection."""
    return chroma_client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def scan_data_directory(data_dir: str) -> list[dict]:
    """
    Scan a data directory for supported files.

    Returns list of dicts with keys: file_path, filename, modality
    """
    supported = get_supported_extensions()
    files = []

    for root, _, filenames in os.walk(data_dir):
        for filename in sorted(filenames):
            ext = os.path.splitext(filename)[1].lower()
            if ext in supported:
                file_path = os.path.join(root, filename)
                try:
                    modality = detect_modality(file_path)
                    files.append({
                        "file_path": file_path,
                        "filename": filename,
                        "modality": modality,
                        "size": os.path.getsize(file_path),
                    })
                except ValueError:
                    continue

    return files


def create_vector_db(
    genai_client,
    data_dir: str,
    db_path: str,
    collection_name: str = "multimodal_rag",
    progress_callback=None,
) -> tuple:
    """
    Create a vector DB from all supported files in a data directory.

    Args:
        genai_client: Google GenAI client
        data_dir: Path to data directory
        db_path: Path for ChromaDB persistent storage
        collection_name: Name of the collection
        progress_callback: Optional callback fn(current, total, filename, status)

    Returns:
        (collection, stats_dict)
    """
    files = scan_data_directory(data_dir)
    total = len(files)

    if total == 0:
        raise ValueError(f"No supported files found in {data_dir}")

    chroma_client = get_chroma_client(db_path)
    collection = get_or_create_collection(chroma_client, collection_name)

    stats = {"total": total, "success": 0, "failed": 0, "modalities": {}}
    failed_files = []

    for i, file_info in enumerate(files):
        file_path = file_info["file_path"]
        filename = file_info["filename"]
        modality = file_info["modality"]

        if progress_callback:
            icon = MODALITY_ICONS.get(modality, "📁")
            progress_callback(i + 1, total, filename, f"{icon} Embedding {modality}: {filename}")

        try:
            embedding, mod = embed_file(genai_client, file_path, rate_limit=1.0)

            doc_id = f"{modality}_{filename}"

            # Check if already exists
            existing = collection.get(ids=[doc_id])
            if existing and existing["ids"]:
                collection.update(
                    ids=[doc_id],
                    embeddings=[embedding.tolist()],
                    metadatas=[{
                        "modality": modality,
                        "file_path": file_path,
                        "filename": filename,
                        "file_size": str(file_info["size"]),
                    }],
                    documents=[filename],
                )
            else:
                collection.add(
                    ids=[doc_id],
                    embeddings=[embedding.tolist()],
                    metadatas=[{
                        "modality": modality,
                        "file_path": file_path,
                        "filename": filename,
                        "file_size": str(file_info["size"]),
                    }],
                    documents=[filename],
                )

            stats["success"] += 1
            stats["modalities"][modality] = stats["modalities"].get(modality, 0) + 1

        except Exception as e:
            stats["failed"] += 1
            failed_files.append((filename, str(e)))
            if progress_callback:
                progress_callback(i + 1, total, filename, f"❌ Failed: {filename} — {e}")

    stats["failed_files"] = failed_files
    return collection, stats


def add_files_to_db(
    genai_client,
    db_path: str,
    file_paths: list[str],
    collection_name: str = "multimodal_rag",
    progress_callback=None,
) -> dict:
    """
    Add new files to an existing vector DB.

    Returns stats dict.
    """
    chroma_client = get_chroma_client(db_path)
    collection = get_or_create_collection(chroma_client, collection_name)

    total = len(file_paths)
    stats = {"total": total, "success": 0, "failed": 0}

    for i, file_path in enumerate(file_paths):
        filename = os.path.basename(file_path)

        try:
            modality = detect_modality(file_path)
        except ValueError as e:
            stats["failed"] += 1
            continue

        if progress_callback:
            icon = MODALITY_ICONS.get(modality, "📁")
            progress_callback(i + 1, total, filename, f"{icon} Embedding: {filename}")

        try:
            embedding, mod = embed_file(genai_client, file_path, rate_limit=1.0)
            doc_id = f"{modality}_{filename}"

            existing = collection.get(ids=[doc_id])
            if existing and existing["ids"]:
                collection.update(
                    ids=[doc_id],
                    embeddings=[embedding.tolist()],
                    metadatas=[{
                        "modality": modality,
                        "file_path": file_path,
                        "filename": filename,
                        "file_size": str(os.path.getsize(file_path)),
                    }],
                    documents=[filename],
                )
            else:
                collection.add(
                    ids=[doc_id],
                    embeddings=[embedding.tolist()],
                    metadatas=[{
                        "modality": modality,
                        "file_path": file_path,
                        "filename": filename,
                        "file_size": str(os.path.getsize(file_path)),
                    }],
                    documents=[filename],
                )

            stats["success"] += 1

        except Exception as e:
            stats["failed"] += 1

    return stats


def load_vector_db(db_path: str, collection_name: str = "multimodal_rag"):
    """Load an existing ChromaDB collection."""
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Vector DB not found at: {db_path}")

    chroma_client = get_chroma_client(db_path)
    try:
        return chroma_client.get_collection(name=collection_name)
    except Exception:
        return None


def search_vector_db(
    collection,
    query_embedding: np.ndarray,
    top_k: int = 5,
    modality_filter: str = None,
) -> list[dict]:
    """
    Search the vector DB with a query embedding.

    Returns list of results sorted by similarity, each containing:
        - rank, filename, modality, file_path, distance, similarity_score
    """
    where_filter = None
    if modality_filter and modality_filter != "all":
        where_filter = {"modality": modality_filter}

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(top_k, collection.count()),
        where=where_filter if where_filter else None,
        include=["metadatas", "distances", "documents"],
    )

    search_results = []
    if results and results["ids"] and results["ids"][0]:
        for i, doc_id in enumerate(results["ids"][0]):
            metadata = results["metadatas"][0][i] if results["metadatas"] else {}
            distance = results["distances"][0][i] if results["distances"] else 0

            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score: 1 - (distance / 2)
            similarity = 1 - (distance / 2)

            search_results.append({
                "rank": i + 1,
                "doc_id": doc_id,
                "filename": metadata.get("filename", "unknown"),
                "modality": metadata.get("modality", "unknown"),
                "file_path": metadata.get("file_path", ""),
                "distance": distance,
                "similarity": round(similarity, 4),
                "icon": MODALITY_ICONS.get(metadata.get("modality", ""), "📁"),
            })

    return search_results


def list_custom_dbs(base_dir: str = "custom_dbs") -> list[str]:
    """List available custom vector DB directories."""
    if not os.path.exists(base_dir):
        return []
    return [
        d for d in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, d))
    ]


def get_collection_stats(collection) -> dict:
    """Get statistics about a collection."""
    count = collection.count()
    if count == 0:
        return {"count": 0, "modalities": {}}

    all_data = collection.get(include=["metadatas"])
    modalities = {}
    for meta in all_data["metadatas"]:
        mod = meta.get("modality", "unknown")
        modalities[mod] = modalities.get(mod, 0) + 1

    return {"count": count, "modalities": modalities}
