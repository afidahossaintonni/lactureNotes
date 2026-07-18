import json
import os
from pathlib import Path

from google import genai
from google.genai import types

MODEL = "gemini-2.5-flash"
CONFIG_PATH = Path(__file__).resolve().parent / "config.json"

client = None


def get_api_key():
    if CONFIG_PATH.exists():
        cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        key = cfg.get("gemini_api_key", "").strip()
        if key:
            return key
    return os.environ.get("GEMINI_API_KEY", "")


def get_client():
    global client
    if client is None:
        key = get_api_key()
        if not key:
            raise RuntimeError("Gemini API key missing. Add it to config.json.")
        client = genai.Client(api_key=key)
    return client


SYSTEM_PROMPT = """You are a study-notes generator for university lectures.

You receive:
1. A lecture transcript (may be informal speech).
2. Slide / PDF text (may include code or OCR noise).
3. Exam questions (optional).

Output STRICT JSON:
{
  "title": str,
  "summary": str,
  "sections": [{"heading": str, "points": [str]}],
  "key_concepts": [{"term": str, "definition": str}],
  "examples": [{"title": str, "content": str}],
  "questions": [{"q": str, "a": str}]
}

Rules:
- title: short topic name.
- summary: 2-3 sentences explaining the topic.
- sections: 3-6 logical sections with bullet points (1-2 sentences each).
- key_concepts: 5-10 must-know terms with short definitions.
- examples: every code snippet from the material, preserved exactly.
- questions: treat these as exam questions worth 4-5 marks and write detailed, exam-ready answers a student can write directly in an exam. Each answer must include a clear definition, a proper explanation of a few sentences, and a concrete example (include a short code snippet if the topic is programming-related). Do NOT give one-line answers. If exam questions are provided, answer the relevant ones in this detailed style using the lecture content; otherwise generate 6-8 important exam-style questions and answer them in this detailed style.
- Output JSON only, no markdown fences.
- Do not invent facts.
- Empty fields should be empty lists [] (or empty string for summary).
"""


def generate_notes(title, transcript, pdf_text, questions):
    parts = []
    parts.append("# Lecture title\n" + title)

    if transcript.strip():
        parts.append("# Transcript\n" + transcript.strip())

    if pdf_text.strip():
        parts.append("# Slides / PDF text\n" + pdf_text.strip())

    if questions:
        joined = ""
        for q in questions:
            if q.strip():
                if joined:
                    joined += "\n\n---\n\n"
                joined += q.strip()
        if joined:
            parts.append("# Exam questions\n" + joined)

    user_msg = "\n\n".join(parts)

    resp = get_client().models.generate_content(
        model=MODEL,
        contents=user_msg,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            temperature=0.3,
        ),
    )

    text = ""
    if resp.text:
        text = resp.text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {
            "title": title,
            "summary": "",
            "sections": [{"heading": "Notes", "points": [text]}],
            "key_concepts": [],
            "examples": [],
            "questions": [],
        }
