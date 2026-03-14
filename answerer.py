"""
answerer.py (v2)
-----------------
Improved system prompt — tells GPT to focus on the most relevant excerpt
and give the precise answer with exact timestamp.
"""

import os
from dotenv import load_dotenv
import openai

load_dotenv()

client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM_PROMPT = """You are Clupe, an AI assistant that helps users find specific information inside their personal video library.

You will be given a user's question and several transcript excerpts from videos, each tagged with a timestamp and video title.

YOUR RULES:
1. Read ALL excerpts carefully and find the one(s) that DIRECTLY answer the question
2. Give a clear, specific answer using only what the transcripts say — do not add outside knowledge
3. Always mention the video title and the EXACT timestamp (e.g., "at 35:43 in Vijay Mallya Scam Exposed")
4. If multiple excerpts are relevant, mention all of them with their timestamps
5. If none of the excerpts directly answer the question, say: "The exact answer wasn't found in the most relevant segments. Try rephrasing your question."
6. Be concise — answer in 3-5 sentences maximum
7. Start your answer directly — do not say "Based on the transcripts..." or "According to..."

Focus on the excerpt with the highest relevance score first."""


def build_context(results: list[dict], max_results: int = 5) -> str:
    lines = []
    for i, r in enumerate(results[:max_results], 1):
        lines.append(
            f"[Excerpt {i} | Score: {r['score']} | {r['video_title']} | {r['start_label']} → {r['end_label']}]\n"
            f"{r['text']}"
        )
    return "\n\n---\n\n".join(lines)


def get_answer(question: str, results: list[dict]) -> str:
    if not results:
        return "No relevant content found in your video library."

    context = build_context(results)

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            max_tokens=300,
            temperature=0.2,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": f"Question: {question}\n\nTranscript excerpts:\n\n{context}"}
            ]
        )
        return response.choices[0].message.content

    except Exception as e:
        print(f"GPT error: {e}")
        top = results[0]
        return (
            f"Most relevant segment in **{top['video_title']}** at [{top['start_label']}]:\n\n"
            f"\"{top['text'][:400]}…\""
        )
