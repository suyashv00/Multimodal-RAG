"""
Multimodal RAG Application — Gradio UI

A modern multimodal RAG system powered by Gemini Embedding 2,
supporting search across text, images, audio, video, and PDFs.
"""

import os
import shutil
import tempfile
import gradio as gr
from dotenv import load_dotenv
from embeddings import get_client, get_supported_extensions, MODALITY_ICONS, detect_modality
from vector_store import (
    create_vector_db,
    load_vector_db,
    search_vector_db,
    list_custom_dbs,
    get_collection_stats,
    get_or_create_collection,
    get_chroma_client,
    add_files_to_db,
)
from rag_pipeline import rag_query

load_dotenv()

# --- Paths ---
DEFAULT_DATA_DIR = "data"
DEFAULT_DB_PATH = "chroma_db"
CUSTOM_DB_BASE = "custom_dbs"
UPLOAD_DIR = "uploads"


# ═══════════════════════════════════════════════════════════════
# Custom CSS for premium dark theme with glassmorphism
# ═══════════════════════════════════════════════════════════════
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

* { font-family: 'Inter', sans-serif !important; }

.gradio-container {
    max-width: 1400px !important;
    margin: auto !important;
}

/* Header styling */
.app-header {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    border-radius: 16px;
    padding: 24px 32px;
    margin-bottom: 16px;
    color: white;
    text-align: center;
}
.app-header h1 {
    font-size: 2rem !important;
    font-weight: 800 !important;
    margin: 0 !important;
    letter-spacing: -0.5px;
}
.app-header p {
    opacity: 0.9;
    margin: 4px 0 0 0 !important;
    font-weight: 300;
}

/* Sidebar styling */
.sidebar-panel {
    background: rgba(30, 30, 60, 0.6) !important;
    backdrop-filter: blur(20px) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 16px !important;
    padding: 20px !important;
}

/* Result cards */
.result-card {
    background: rgba(40, 40, 80, 0.4);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 12px;
    padding: 16px;
    margin: 8px 0;
    transition: all 0.3s ease;
}
.result-card:hover {
    border-color: rgba(102, 126, 234, 0.4);
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(102, 126, 234, 0.15);
}

/* Modality badges */
.badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
.badge-image { background: rgba(99, 102, 241, 0.2); color: #818cf8; }
.badge-text { background: rgba(16, 185, 129, 0.2); color: #34d399; }
.badge-audio { background: rgba(245, 158, 11, 0.2); color: #fbbf24; }
.badge-video { background: rgba(239, 68, 68, 0.2); color: #f87171; }
.badge-pdf { background: rgba(168, 85, 247, 0.2); color: #c084fc; }

/* Stats display */
.stats-box {
    background: linear-gradient(135deg, rgba(102, 126, 234, 0.15), rgba(118, 75, 162, 0.15));
    border: 1px solid rgba(102, 126, 234, 0.2);
    border-radius: 12px;
    padding: 16px;
    text-align: center;
}

/* Search button */
.search-btn {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    border: none !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    padding: 12px 32px !important;
    border-radius: 12px !important;
    transition: all 0.3s ease !important;
}
.search-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 32px rgba(102, 126, 234, 0.4) !important;
}

/* Upload zone */
.upload-zone {
    border: 2px dashed rgba(102, 126, 234, 0.4) !important;
    border-radius: 16px !important;
    background: rgba(102, 126, 234, 0.05) !important;
    transition: all 0.3s ease !important;
}
.upload-zone:hover {
    border-color: rgba(102, 126, 234, 0.8) !important;
    background: rgba(102, 126, 234, 0.1) !important;
}

.link-text a {
    color: #818cf8 !important;
    text-decoration: none !important;
    font-weight: 500 !important;
}
.link-text a:hover {
    text-decoration: underline !important;
}
"""


# ═══════════════════════════════════════════════════════════════
# Helper Functions
# ═══════════════════════════════════════════════════════════════

def validate_api_key(api_key: str) -> tuple[str, bool]:
    """Test the API key by making a small request."""
    if not api_key or len(api_key) < 10:
        return "❌ Please enter a valid API key.", False
    try:
        client = get_client(api_key)
        # Quick test
        client.models.embed_content(
            model="gemini-embedding-2-preview",
            contents="test",
        )
        return "✅ API key is valid! Connected to Gemini.", True
    except Exception as e:
        return f"❌ Invalid key: {str(e)[:100]}", False


def get_db_stats_text(db_path: str, collection_name: str = "multimodal_rag") -> str:
    """Get formatted stats for a vector DB."""
    try:
        collection = load_vector_db(db_path, collection_name)
        if collection is None:
            return "📭 No collection found. Build the vector DB first."
        stats = get_collection_stats(collection)
        lines = [f"📊 **{stats['count']} documents** indexed\n"]
        for mod, count in sorted(stats["modalities"].items()):
            icon = MODALITY_ICONS.get(mod, "📁")
            lines.append(f"  {icon} {mod.capitalize()}: **{count}**")
        return "\n".join(lines)
    except Exception as e:
        return f"📭 No vector DB found. Create one from the data directory."


def build_default_db(api_key: str, progress=gr.Progress(track_tqdm=True)):
    """Build the default vector DB from data/ directory."""
    if not api_key:
        return "❌ Please enter your API key first."

    client = get_client(api_key)
    status_lines = []

    def on_progress(current, total, filename, status):
        status_lines.append(status)
        progress(current / total, desc=status)

    try:
        collection, stats = create_vector_db(
            client, DEFAULT_DATA_DIR, DEFAULT_DB_PATH,
            progress_callback=on_progress,
        )
        summary = (
            f"✅ **Vector DB created successfully!**\n\n"
            f"📊 **{stats['success']}/{stats['total']}** files embedded\n"
        )
        for mod, count in stats["modalities"].items():
            icon = MODALITY_ICONS.get(mod, "📁")
            summary += f"  {icon} {mod.capitalize()}: **{count}**\n"
        if stats["failed"] > 0:
            summary += f"\n⚠️ {stats['failed']} files failed"
        return summary
    except Exception as e:
        return f"❌ Error: {str(e)}"


def do_search(
    api_key, query_text, query_image, query_audio, top_k, db_choice, custom_db_name
):
    """Execute a multimodal search."""
    if not api_key:
        return (
            "❌ Please enter your API key.",
            [], None, None, None, ""
        )

    # Select DB
    if db_choice == "Custom" and custom_db_name:
        db_path = os.path.join(CUSTOM_DB_BASE, custom_db_name)
    else:
        db_path = DEFAULT_DB_PATH

    collection = load_vector_db(db_path)
    if collection is None:
        return (
            "❌ Vector DB not found. Please build it first.",
            [], None, None, None, ""
        )

    client = get_client(api_key)

    # Handle query image path
    query_image_path = None
    if query_image is not None:
        if isinstance(query_image, str):
            query_image_path = query_image
        elif hasattr(query_image, "name"):
            query_image_path = query_image.name

    # Handle query audio path
    query_audio_path = None
    if query_audio is not None:
        if isinstance(query_audio, str):
            query_audio_path = query_audio
        elif isinstance(query_audio, tuple):
            query_audio_path = query_audio[0] if query_audio[0] else None

    try:
        result = rag_query(
            client, collection,
            query=query_text if query_text else None,
            query_image_path=query_image_path,
            query_audio_path=query_audio_path,
            top_k=int(top_k),
        )
    except Exception as e:
        return (
            f"❌ Search failed: {str(e)}",
            [], None, None, None, ""
        )

    # Build results markdown
    results_md = ""
    if result["results"]:
        results_md = f"### 🔍 Found {len(result['results'])} results\n\n"
        results_md += "| Rank | Type | File | Similarity |\n|------|------|------|------------|\n"
        for r in result["results"]:
            results_md += (
                f"| #{r['rank']} | {r['icon']} {r['modality'].upper()} | "
                f"`{r['filename']}` | **{r['similarity']:.4f}** |\n"
            )
    else:
        results_md = "📭 No results found. Try a different query."

    # Collect outputs
    gallery_images = []
    for f in result["result_files"].get("image", []):
        if os.path.exists(f["path"]):
            gallery_images.append((f["path"], f"{f['filename']} ({f['similarity']:.3f})"))

    first_audio = None
    audio_files = result["result_files"].get("audio", [])
    if audio_files and os.path.exists(audio_files[0]["path"]):
        first_audio = audio_files[0]["path"]

    first_video = None
    video_files = result["result_files"].get("video", [])
    if video_files and os.path.exists(video_files[0]["path"]):
        first_video = video_files[0]["path"]

    response_text = result.get("response", "")

    return (
        results_md,
        gallery_images if gallery_images else [],
        first_audio,
        first_video,
        None,  # placeholder for file
        response_text,
    )


def handle_upload_and_create_db(api_key, files, db_name, progress=gr.Progress(track_tqdm=True)):
    """Handle file uploads and create a custom vector DB."""
    if not api_key:
        return "❌ Please enter your API key first."
    if not files:
        return "❌ Please upload at least one file."
    if not db_name or not db_name.strip():
        return "❌ Please provide a name for the vector DB."

    db_name = db_name.strip().replace(" ", "_").lower()
    db_path = os.path.join(CUSTOM_DB_BASE, db_name)
    upload_data_dir = os.path.join(UPLOAD_DIR, db_name)
    os.makedirs(upload_data_dir, exist_ok=True)

    # Copy uploaded files to organized directory
    copied_files = []
    validation_errors = []
    supported = get_supported_extensions()

    for file in files:
        if isinstance(file, str):
            file_path = file
        else:
            file_path = file.name if hasattr(file, "name") else str(file)

        filename = os.path.basename(file_path)
        ext = os.path.splitext(filename)[1].lower()

        if ext not in supported:
            validation_errors.append(f"⚠️ Skipped `{filename}` — unsupported type `{ext}`")
            continue

        dest = os.path.join(upload_data_dir, filename)
        shutil.copy2(file_path, dest)
        copied_files.append(dest)

    if not copied_files:
        errors_text = "\n".join(validation_errors) if validation_errors else ""
        return f"❌ No valid files to process.\n{errors_text}"

    client = get_client(api_key)
    status_lines = []

    def on_progress(current, total, filename, status):
        status_lines.append(status)
        progress(current / total, desc=status)

    try:
        collection, stats = create_vector_db(
            client, upload_data_dir, db_path,
            collection_name="multimodal_rag",
            progress_callback=on_progress,
        )
        summary = f"✅ **Custom Vector DB '{db_name}' created!**\n\n"
        summary += f"📊 **{stats['success']}/{stats['total']}** files embedded\n"
        for mod, count in stats["modalities"].items():
            icon = MODALITY_ICONS.get(mod, "📁")
            summary += f"  {icon} {mod.capitalize()}: **{count}**\n"
        if validation_errors:
            summary += "\n" + "\n".join(validation_errors)
        if stats["failed"] > 0:
            summary += f"\n\n⚠️ {stats['failed']} files failed to embed"
        summary += f"\n\n💡 Switch to this DB on the Search page using 'Custom' option."
        return summary
    except Exception as e:
        return f"❌ Error creating vector DB: {str(e)}"


def refresh_custom_dbs():
    """Refresh the list of available custom DBs."""
    dbs = list_custom_dbs(CUSTOM_DB_BASE)
    return gr.update(choices=dbs, value=dbs[0] if dbs else None)


# ═══════════════════════════════════════════════════════════════
# Build the Gradio App
# ═══════════════════════════════════════════════════════════════

THEME = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="purple",
    neutral_hue="slate",
    font=gr.themes.GoogleFont("Inter"),
)


def create_app():
    with gr.Blocks(
        title="Multimodal RAG — Gemini Embedding 2",
    ) as app:

        # State
        api_key_state = gr.State("")

        # ─── Header ───
        gr.HTML("""
        <div class="app-header">
            <h1>🔮 Multimodal RAG</h1>
            <p>Powered by Gemini Embedding 2 — Search across Text, Images, Audio, Video & PDFs</p>
        </div>
        """)

        with gr.Tabs() as tabs:

            # ═══════════════════════════════════════════
            # TAB 1: Search
            # ═══════════════════════════════════════════
            with gr.Tab("🔍 Search", id="search"):
                with gr.Row():

                    # ─── Sidebar ───
                    with gr.Column(scale=1, min_width=320):
                        gr.Markdown("### ⚙️ Configuration")

                        api_key_input = gr.Textbox(
                            label="🔑 Gemini API Key",
                            placeholder="Enter your API key...",
                            type="password",
                            info="Required for embeddings and generation",
                        )
                        gr.Markdown(
                            '🔗 [Get your free API key →](https://aistudio.google.com/apikey)',
                            elem_classes=["link-text"],
                        )
                        api_status = gr.Markdown("⏳ Waiting for API key...")

                        def on_api_key_change(key):
                            msg, valid = validate_api_key(key)
                            return msg, key if valid else ""

                        api_key_input.change(
                            fn=on_api_key_change,
                            inputs=[api_key_input],
                            outputs=[api_status, api_key_state],
                        )

                        gr.Markdown("---")
                        gr.Markdown("### 📦 Vector Database")

                        db_choice = gr.Radio(
                            choices=["Default", "Custom"],
                            value="Default",
                            label="Select Vector DB",
                            info="Default uses data/ directory",
                        )

                        custom_db_dropdown = gr.Dropdown(
                            choices=list_custom_dbs(CUSTOM_DB_BASE),
                            label="Custom DB",
                            visible=False,
                            interactive=True,
                        )

                        db_choice.change(
                            fn=lambda choice: gr.update(visible=(choice == "Custom")),
                            inputs=[db_choice],
                            outputs=[custom_db_dropdown],
                        )

                        db_stats = gr.Markdown(get_db_stats_text(DEFAULT_DB_PATH))

                        build_db_btn = gr.Button(
                            "🔨 Build Default Vector DB",
                            variant="secondary",
                            size="sm",
                        )
                        build_status = gr.Markdown("")
                        build_db_btn.click(
                            fn=build_default_db,
                            inputs=[api_key_state],
                            outputs=[build_status],
                        ).then(
                            fn=lambda: get_db_stats_text(DEFAULT_DB_PATH),
                            outputs=[db_stats],
                        )

                    # ─── Main Content ───
                    with gr.Column(scale=3):
                        gr.Markdown("### 🔍 Multimodal Search")
                        gr.Markdown(
                            "Search with **text**, **image**, or **audio** — "
                            "the system finds results across all modalities!"
                        )

                        with gr.Row():
                            with gr.Column(scale=3):
                                query_text = gr.Textbox(
                                    label="📝 Text Query",
                                    placeholder="e.g., 'Show me images of animals' or 'Find AI-related PDFs'",
                                    lines=2,
                                )
                            with gr.Column(scale=1):
                                top_k_slider = gr.Slider(
                                    minimum=1, maximum=10, value=5, step=1,
                                    label="Top K Results",
                                )

                        with gr.Row():
                            query_image = gr.Image(
                                label="🖼️ Image Query (optional)",
                                type="filepath",
                                height=150,
                            )
                            query_audio = gr.Audio(
                                label="🔊 Audio Query (optional)",
                                type="filepath",
                            )

                        search_btn = gr.Button(
                            "🚀 Search",
                            variant="primary",
                            size="lg",
                            elem_classes=["search-btn"],
                        )

                        gr.Markdown("---")

                        # Results area
                        results_md = gr.Markdown("*Results will appear here...*")

                        with gr.Row():
                            result_gallery = gr.Gallery(
                                label="🖼️ Image Results",
                                columns=3,
                                height=300,
                                visible=True,
                            )

                        with gr.Row():
                            with gr.Column():
                                result_audio = gr.Audio(
                                    label="🔊 Top Audio Result",
                                    visible=True,
                                )
                            with gr.Column():
                                result_video = gr.Video(
                                    label="🎥 Top Video Result",
                                    visible=True,
                                )

                        result_file = gr.File(
                            label="📄 Document Results",
                            visible=False,
                        )

                        gr.Markdown("---")
                        gr.Markdown("### 🤖 RAG Response")
                        rag_response = gr.Markdown("*AI-generated answer will appear here...*")

                        search_btn.click(
                            fn=do_search,
                            inputs=[
                                api_key_state, query_text, query_image,
                                query_audio, top_k_slider, db_choice, custom_db_dropdown,
                            ],
                            outputs=[
                                results_md, result_gallery, result_audio,
                                result_video, result_file, rag_response,
                            ],
                        )

            # ═══════════════════════════════════════════
            # TAB 2: Upload & Create DB
            # ═══════════════════════════════════════════
            with gr.Tab("📤 Upload & Create DB", id="upload"):
                with gr.Row():
                    with gr.Column(scale=1, min_width=320):
                        gr.Markdown("### 📋 Supported File Types")
                        gr.Markdown("""
**Gemini Embedding 2 Constraints:**

| Type | Formats | Limits |
|------|---------|--------|
| 📝 Text | `.txt`, `.md`, `.csv`, `.json` | Up to 8192 tokens |
| 🖼️ Images | `.png`, `.jpeg`, `.jpg` | Up to 6 per request |
| 🎥 Video | `.mp4`, `.mov` | Up to 120 seconds |
| 🔊 Audio | `.mp3`, `.wav`, `.ogg`, `.flac` | Native ingestion |
| 📄 PDF | `.pdf` | Up to 6 pages |
                        """)

                        gr.Markdown("---")
                        gr.Markdown("### 📦 Your Custom DBs")
                        custom_db_list = gr.Markdown(
                            "\n".join(
                                [f"• {db}" for db in list_custom_dbs(CUSTOM_DB_BASE)]
                            ) or "*No custom DBs yet*"
                        )

                    with gr.Column(scale=3):
                        gr.Markdown("### 📤 Upload Files & Create Vector DB")
                        gr.Markdown(
                            "Upload your multimodal files, and we'll embed them using "
                            "Gemini Embedding 2 to create a searchable vector database."
                        )

                        upload_api_key = gr.Textbox(
                            label="🔑 Gemini API Key",
                            placeholder="Enter your API key...",
                            type="password",
                        )

                        upload_files = gr.File(
                            label="📁 Drop your files here",
                            file_count="multiple",
                            file_types=[
                                ".txt", ".md", ".csv", ".json",
                                ".png", ".jpg", ".jpeg",
                                ".mp4", ".mov",
                                ".mp3", ".wav", ".ogg", ".flac",
                                ".pdf",
                            ],
                            elem_classes=["upload-zone"],
                        )

                        db_name_input = gr.Textbox(
                            label="📛 Vector DB Name",
                            placeholder="e.g., my_project_docs",
                            info="A short identifier for your database",
                        )

                        create_db_btn = gr.Button(
                            "⚡ Create Vector DB",
                            variant="primary",
                            size="lg",
                            elem_classes=["search-btn"],
                        )

                        upload_status = gr.Markdown("")

                        create_db_btn.click(
                            fn=handle_upload_and_create_db,
                            inputs=[upload_api_key, upload_files, db_name_input],
                            outputs=[upload_status],
                        ).then(
                            fn=refresh_custom_dbs,
                            outputs=[custom_db_dropdown],
                        ).then(
                            fn=lambda: "\n".join(
                                [f"• {db}" for db in list_custom_dbs(CUSTOM_DB_BASE)]
                            ) or "*No custom DBs yet*",
                            outputs=[custom_db_list],
                        )

    return app


# ═══════════════════════════════════════════════════════════════
# Entry Point
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = create_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
        css=CUSTOM_CSS,
        theme=THEME,
    )
