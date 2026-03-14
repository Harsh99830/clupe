"""
search.py (v3 — pure semantic search, no keyword matching)
------------------------------------------------------------
The right approach:
- Trust OpenAI embeddings completely for meaning-based search
- Fetch top 8 candidates, return them ranked purely by vector similarity
- No keyword boost — that was actually hurting accuracy
"""

import os
from pathlib import Path
from dotenv import load_dotenv
import openai
import chromadb

load_dotenv()

DB_PATH         = Path(__file__).parent / "clupe_db"
EMBED_MODEL     = "text-embedding-3-small"
COLLECTION_NAME = "clupe"

client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


class ClupeSearch:
    def __init__(self, top_k: int = 5):
        self.top_k = top_k
        chroma_client = chromadb.PersistentClient(path=str(DB_PATH))
        self.collection = chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )
        print(f"🔍  Search engine ready — {self.collection.count()} chunks in DB.")

    def embed_query(self, query: str) -> list[float]:
        """Convert user question into a meaning vector using OpenAI."""
        response = client.embeddings.create(model=EMBED_MODEL, input=[query])
        return response.data[0].embedding

    def search(self, query: str, video_title: str = None) -> list[dict]:
        """
        Pure semantic search — no keyword matching.
        The OpenAI embedding model understands meaning, synonyms,
        and context automatically. We just trust it.
        """
        query_embedding = self.embed_query(query)

        where = {"video_title": {"$eq": video_title}} if video_title else None

        fetch_n = min(self.top_k, self.collection.count())
        if fetch_n == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=fetch_n,
            where=where,
            include=["documents", "metadatas", "distances"]
        )

        output = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            output.append({
                "score":       round(1 - dist, 4),   # cosine similarity, 1.0 = perfect match
                "video_title": meta["video_title"],
                "start_sec":   meta["start_sec"],
                "end_sec":     meta["end_sec"],
                "start_label": meta["start_label"],
                "end_label":   meta["end_label"],
                "chunk_index": meta["chunk_index"],
                "text":        doc,
            })

        return output

    def list_videos(self) -> list[str]:
        results = self.collection.get(include=["metadatas"])
        seen, videos = set(), []
        for meta in results["metadatas"]:
            t = meta["video_title"]
            if t not in seen:
                seen.add(t)
                videos.append(t)
        return sorted(videos)

    def total_chunks(self) -> int:
        return self.collection.count()
