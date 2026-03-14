"""
app.py (v3 — serves index.html so YouTube embeds work)
"""

import sys
import traceback

print("Step 1: Python started", flush=True)

try:
    import json
    print("Step 2: json ok", flush=True)
    from pathlib import Path
    print("Step 3: pathlib ok", flush=True)
    from flask import Flask, request, jsonify, send_from_directory
    print("Step 4: flask ok", flush=True)
    from flask_cors import CORS
    print("Step 5: flask_cors ok", flush=True)
except Exception as e:
    print(f"\n❌ IMPORT ERROR (flask): {e}")
    traceback.print_exc()
    sys.exit(1)

try:
    from search import ClupeSearch
    print("Step 6: search ok", flush=True)
except Exception as e:
    print(f"\n❌ IMPORT ERROR (search): {e}")
    traceback.print_exc()
    sys.exit(1)

try:
    from answerer import get_answer
    print("Step 7: answerer ok", flush=True)
except Exception as e:
    print(f"\n❌ IMPORT ERROR (answerer): {e}")
    traceback.print_exc()
    sys.exit(1)

app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app)
print("Step 8: Flask app created", flush=True)

try:
    searcher = ClupeSearch(top_k=5)
    print("Step 9: ClupeSearch ready", flush=True)
except Exception as e:
    print(f"\n❌ SEARCHER ERROR: {e}")
    traceback.print_exc()
    searcher = None

# Load video URL map
URLS_PATH  = Path(__file__).parent / "video_urls.json"
VIDEO_URLS = {}
if URLS_PATH.exists():
    with open(URLS_PATH, "r") as f:
        VIDEO_URLS = json.load(f)
print(f"Step 10: Loaded {len(VIDEO_URLS)} video URLs", flush=True)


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


@app.route("/api/thumbnail/<video_id>")
def thumbnail(video_id):
    """Proxy YouTube thumbnail to avoid CORS/referrer issues on localhost."""
    import urllib.request
    url = f"https://img.youtube.com/vi/{video_id}/mqdefault.jpg"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = resp.read()
        from flask import Response
        return Response(data, content_type="image/jpeg",
                        headers={"Cache-Control": "public, max-age=86400"})
    except Exception:
        # Return a 1x1 transparent placeholder
        from flask import Response
        import base64
        placeholder = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        )
        return Response(placeholder, content_type="image/png")


if __name__ == "__main__":
    print("\n🚀  Clupe running at http://localhost:5050")
    print("    Open this URL in your browser — do NOT open index.html directly\n")
    app.run(debug=True, port=5050)
