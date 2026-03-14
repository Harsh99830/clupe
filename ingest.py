"""
ingest.py (v3 — smaller chunks for cleaner embeddings)
--------------------------------------------------------
Key insight:
  Smaller chunks = each chunk covers ONE idea = embedding is focused
  = semantic search finds the right moment more precisely.

  20s chunks with 5s overlap strikes the best balance between:
  - Enough context for the embedding to understand the idea
  - Small enough that one chunk doesn't mix multiple topics together
"""

import os
import re
import shutil
from pathlib import Path
from tqdm import tqdm
from dotenv import load_dotenv
import openai
import chromadb

load_dotenv()

TRANSCRIPTS_DIR = Path(__file__).parent / "transcripts"
DB_PATH         = Path(__file__).parent / "clupe_db"
CHUNK_SECONDS   = 20        # each chunk = ~one idea/moment
OVERLAP_SECONDS = 5         # small overlap so moments at boundaries aren't missed
EMBED_MODEL     = "text-embedding-3-small"
COLLECTION_NAME = "clupe"

client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ── helpers ───────────────────────────────────────────────────────────────────

def timestamp_to_seconds(ts: str) -> float:
    parts = [float(p) for p in ts.strip().split(":")]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    elif len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    return 0.0


def seconds_to_label(seconds: float) -> str:
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"


def parse_transcript(filepath: Path) -> list[dict]:
    """Parse MM:SS text lines into a list of {start_sec, text} dicts."""
    lines   = []
    pattern = re.compile(r"^(\d{1,2}:\d{2}(?::\d{2})?)\s+(.+)$")

    with open(filepath, "r", encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            m = pattern.match(raw)
            if m:
                ts, text = m.group(1), m.group(2)
                text = (text
                        .replace("&amp;", "&")
                        .replace("&lt;",  "<")
                        .replace("&gt;",  ">")
                        .strip())
                # skip asterisk-only formatting lines
                if text.startswith("*") and text.endswith("*"):
                    continue
                lines.append({"start_sec": timestamp_to_seconds(ts), "text": text})
    return lines


def chunk_lines(lines: list[dict],
                chunk_sec: int   = CHUNK_SECONDS,
                overlap_sec: int = OVERLAP_SECONDS) -> list[dict]:
    """
    Sliding window chunker.
    Window moves forward by (chunk_sec - overlap_sec) each step.
    Each chunk gathers all lines whose start_sec falls inside the window.
    """
    if not lines:
        return []

    chunks    = []
    step      = chunk_sec - overlap_sec
    t_start   = lines[0]["start_sec"]
    t_max     = lines[-1]["start_sec"]

    while t_start <= t_max:
        t_end        = t_start + chunk_sec
        window_lines = [l for l in lines if t_start <= l["start_sec"] < t_end]

        if window_lines:
            text = " ".join(l["text"] for l in window_lines)
            # skip duplicate chunks (can happen near the end)
            if not chunks or chunks[-1]["text"] != text:
                chunks.append({
                    "chunk_index": len(chunks),
                    "start_sec":   window_lines[0]["start_sec"],
                    "end_sec":     window_lines[-1]["start_sec"],
                    "text":        text,
                })

        t_start += step

    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed texts with OpenAI."""
    BATCH, all_emb = 500, []
    for i in range(0, len(texts), BATCH):
        resp = client.embeddings.create(model=EMBED_MODEL, input=texts[i:i+BATCH])
        all_emb.extend([e.embedding for e in resp.data])
    return all_emb


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    # Always rebuild from scratch for clean results
    if DB_PATH.exists():
        print("🗑️   Wiping old database — rebuilding with 20s chunks…\n")
        shutil.rmtree(DB_PATH)

    DB_PATH.mkdir(parents=True, exist_ok=True)
    chroma  = chromadb.PersistentClient(path=str(DB_PATH))
    col     = chroma.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    txt_files = sorted(TRANSCRIPTS_DIR.glob("*.txt"))
    print(f"📄  {len(txt_files)} transcript files found.\n")

    total = 0
    for fp in tqdm(txt_files, desc="Ingesting"):
        title  = fp.stem
        lines  = parse_transcript(fp)
        if not lines:
            tqdm.write(f"  ⚠️  Skipped (no parseable lines): {title}")
            continue

        chunks = chunk_lines(lines)
        texts  = [c["text"] for c in chunks]
        tqdm.write(f"  ✅  {title}: {len(lines)} lines → {len(chunks)} chunks")

        embeddings = embed_texts(texts)

        col.upsert(
            ids        = [f"{title}__chunk_{c['chunk_index']}" for c in chunks],
            embeddings = embeddings,
            documents  = texts,
            metadatas  = [
                {
                    "video_title": title,
                    "start_sec":   c["start_sec"],
                    "end_sec":     c["end_sec"],
                    "start_label": seconds_to_label(c["start_sec"]),
                    "end_label":   seconds_to_label(c["end_sec"]),
                    "chunk_index": c["chunk_index"],
                }
                for c in chunks
            ],
        )
        total += len(chunks)

    print(f"\n✅  Done!  Total chunks stored: {col.count()}")
    print(f"    Average chunks per video: {col.count() // len(txt_files)}")


if __name__ == "__main__":
    main()
