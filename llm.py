"""
LLM backend for the Chain-of-Thought demo.

Uses any OpenAI-compatible chat-completions endpoint with streaming. This covers
Groq (default, free + fast + large models), OpenAI, Together, OpenRouter, etc.
Configure with environment variables (see .env.example):

  LLM_API_KEY   your key
  LLM_BASE_URL  default https://api.groq.com/openai/v1
  LLM_MODEL     default llama-3.3-70b-versatile

If no LLM_API_KEY is set, the app runs in MOCK mode: it streams a canned but
realistic response so you can see the interface work without a key. Mock mode is
clearly labelled in the UI and does not actually reason about your problem.
"""

import asyncio
import json
import os

import httpx

try:
    from dotenv import load_dotenv
    load_dotenv()  # read a local .env file if present
except ImportError:
    pass

BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
API_KEY = os.environ.get("LLM_API_KEY", "").strip()
MODEL = os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile")

IS_MOCK = not bool(API_KEY)


async def stream_completion(prompt: str, mode: str, temperature: float = 0.0):
    """Async generator yielding text chunks from the model for a raw text prompt."""
    if IS_MOCK:
        async for chunk in _mock_stream(prompt, mode):
            yield chunk
        return

    url = f"{BASE_URL}/chat/completions"
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": 512,
        "stream": True,
        "stop": ["\n\nQ:", "\nQ:"],  # stop before hallucinating a new exemplar
    }
    async with httpx.AsyncClient(timeout=60.0) as client:
        async with client.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", "ignore")[:300]
                raise RuntimeError(f"LLM API {resp.status_code}: {body}")
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                    delta = obj["choices"][0]["delta"].get("content", "")
                    if delta:
                        yield delta
                except (json.JSONDecodeError, KeyError, IndexError):
                    continue


# --------------------------------------------------------------------------- #
# Mock mode: stream a believable response so the UI works without an API key.
# --------------------------------------------------------------------------- #
from prompts import DEMO_PROBLEMS, extract_answer  # noqa: E402


def _known_answer(prompt: str):
    for d in DEMO_PROBLEMS:
        if d["q"][:40] in prompt:
            return d["answer"]
    return None


async def _emit(text, chunk=3, delay=0.03):
    words = text.split(" ")
    for i in range(0, len(words), chunk):
        yield " ".join(words[i:i + chunk]) + " "
        await asyncio.sleep(delay)


async def _mock_stream(prompt: str, mode: str):
    ans = _known_answer(prompt) or "42"
    if mode == "standard":
        # Standard prompting often commits to an answer with no working — and for
        # multi-step problems that is exactly where it tends to slip.
        wrong = str(int(ans) + 7) if ans.isdigit() else ans
        async for c in _emit(f"The answer is {wrong}."):
            yield c
    else:
        reasoning = (
            "Let's think step by step. First I identify the quantities in the problem "
            "and how they combine. I work through each operation in order, keeping a "
            "running total, and check the units make sense. Carrying that arithmetic "
            f"through to the end gives the result. The answer is {ans}."
        )
        async for c in _emit(reasoning):
            yield c
