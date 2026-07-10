"""Shared Gemini client for generation and embeddings."""

import os
import time

from dotenv import load_dotenv
from google import genai
from tenacity import retry, stop_after_attempt, wait_exponential

load_dotenv()

MODEL_GENERATE = "gemini-3.1-flash-lite"
MODEL_EMBED = "gemini-embedding-001"
RATE_LIMIT_SLEEP = 4.0

_client: genai.Client | None = None


def get_client() -> genai.Client:
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not set. Copy .env.example to .env and add your key.")
        _client = genai.Client(api_key=api_key)
    return _client


@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=2, min=4, max=60))
def generate(prompt: str, temperature: float = 0.7) -> str:
    client = get_client()
    response = client.models.generate_content(
        model=MODEL_GENERATE,
        contents=prompt,
        config={"temperature": temperature},
    )
    time.sleep(RATE_LIMIT_SLEEP)
    return (response.text or "").strip()


@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=2, min=4, max=60))
def embed(text: str) -> list[float]:
    client = get_client()
    response = client.models.embed_content(
        model=MODEL_EMBED,
        contents=text,
    )
    time.sleep(RATE_LIMIT_SLEEP)
    return list(response.embeddings[0].values)
