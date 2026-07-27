"""
Chain-of-Thought Prompting — Live
---------------------------------
FastAPI backend that reproduces the paper's core experiment on a problem you type:
it prompts the SAME model two ways — Standard (answer-only exemplars) and
Chain-of-Thought (exemplars that show the reasoning) — and streams both
generations live over Server-Sent Events so you can watch the difference.

Run:
  uvicorn server:app --reload --port 8000
Then open http://localhost:8000
"""

import asyncio
import json
import os
import time

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

import llm
from prompts import (DEMO_PROBLEMS, EXEMPLARS, build_prompt, extract_answer,
                     answers_match)

HERE = os.path.dirname(__file__)
app = FastAPI(title="Chain-of-Thought Prompting — Live")


def sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


def ground_truth_for(question: str):
    q = question.strip().lower()
    for d in DEMO_PROBLEMS:
        if d["q"].strip().lower() == q:
            return d["answer"]
    return None


async def run_comparison(question: str):
    gt = ground_truth_for(question)
    yield sse({"stage": "start", "question": question, "model": llm.MODEL,
               "mock": llm.IS_MOCK, "n_shots": len(EXEMPLARS),
               "ground_truth": gt})
    await asyncio.sleep(0.2)

    results = {}
    for track in ("standard", "cot"):
        prompt = build_prompt(question, track)
        yield sse({"stage": "track_start", "track": track,
                   "prompt_chars": len(prompt)})
        await asyncio.sleep(0.15)

        collected = []
        t0 = time.time()
        try:
            async for chunk in llm.stream_completion(prompt, track):
                collected.append(chunk)
                yield sse({"stage": "chunk", "track": track, "text": chunk})
        except Exception as e:  # network/API errors surface in the UI
            yield sse({"stage": "error", "track": track, "message": str(e)[:200]})
            return

        full = "".join(collected).strip()
        ans = extract_answer(full)
        results[track] = ans
        yield sse({"stage": "track_answer", "track": track, "answer": ans,
                   "elapsed": round(time.time() - t0, 2),
                   "chars": len(full)})
        await asyncio.sleep(0.2)

    verdict = {
        "stage": "verdict",
        "standard": results.get("standard"),
        "cot": results.get("cot"),
        "ground_truth": gt,
    }
    if gt is not None:
        verdict["standard_correct"] = answers_match(results.get("standard"), gt)
        verdict["cot_correct"] = answers_match(results.get("cot"), gt)
    else:
        verdict["agree"] = answers_match(results.get("standard"), results.get("cot"))
    yield sse(verdict)
    yield sse({"stage": "complete"})


@app.get("/ask")
async def ask(question: str = ""):
    q = question.strip() or DEMO_PROBLEMS[0]["q"]
    return StreamingResponse(run_comparison(q), media_type="text/event-stream")


@app.get("/config")
def config():
    return {"model": llm.MODEL, "mock": llm.IS_MOCK, "base_url": llm.BASE_URL,
            "n_shots": len(EXEMPLARS)}


@app.get("/demos")
def demos():
    return {"problems": [d["q"] for d in DEMO_PROBLEMS]}


@app.get("/exemplars")
def exemplars():
    """Expose the few-shot exemplars so the UI can show both prompt styles."""
    return {
        "standard": [{"q": q, "a": f"The answer is {s}."} for (q, s, c) in EXEMPLARS],
        "cot": [{"q": q, "a": f"{c} The answer is {s}."} for (q, s, c) in EXEMPLARS],
    }


app.mount("/static", StaticFiles(directory=os.path.join(HERE, "static")), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))
