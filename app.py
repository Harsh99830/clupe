"""
app.py (v3 — serves index.html so YouTube embeds work)
"""

import json
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from search import ClupeSearch
from answerer import get_answer

app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)

searcher = ClupeSearch(top_k=5)

# Load video URL map
URLS_PATH  = Path(__file__).parent / "video_urls.json"
VIDEO_URLS = {}
if URLS_PATH.exists():
    with open(URLS_PATH, "r") as f:
        VIDEO_URLS = json.load(f)


def get_youtube_id(url: str) -> str:
    if not url:
        return ""
    if "v=" in url:
        return url.split("v=")[-1].split("&")[0]
    if "youtu.be/" in url:
        return url.split("youtu.be/")[-1].split("?")[0]
    return ""


# ── Serve frontend ────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the frontend HTML — must be served via HTTP for YouTube embeds to work."""
    return send_from_directory('.', 'index.html')


# ── API routes ────────────────────────────────────────────────────────────────

@app.route("/api/ask", methods=["POST"])
def ask():
    body        = request.get_json(force=True)
    question    = body.get("question", "").strip()
    video_title = body.get("video_title", None)

    if not question:
        return jsonify({"error": "question is required"}), 400

    results = searcher.search(question, video_title=video_title)
    answer  = get_answer(question, results)

    formatted = []
    for r in results:
        yt_url    = VIDEO_URLS.get(r["video_title"], "")
        yt_id     = get_youtube_id(yt_url)
        start_sec = int(r["start_sec"])

        formatted.append({
            "video_title": r["video_title"],
            "start_label": r["start_label"],
            "end_label":   r["end_label"],
            "start_sec":   start_sec,
            "score":       r["score"],
            "text":        r["text"][:300] + ("…" if len(r["text"]) > 300 else ""),
            "youtube_url": f"{yt_url}&t={start_sec}s" if yt_url else "",
            "youtube_id":  yt_id,
            "embed_url":   f"https://www.youtube-nocookie.com/embed/{yt_id}?start={start_sec}&autoplay=0&rel=0&modestbranding=1&showinfo=0" if yt_id else "",
        })

    return jsonify({"answer": answer, "results": formatted})


@app.route("/api/videos", methods=["GET"])
def videos():
    return jsonify({"videos": searcher.list_videos()})


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "total_chunks": searcher.total_chunks()})


if __name__ == "__main__":
    print("🚀  Clupe running at http://localhost:5050")
    print("    Open this URL in your browser — do NOT open index.html directly")
    app.run(debug=True, port=5050)
