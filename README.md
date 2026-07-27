# Chain-of-Thought Prompting — Live

An interactive reproduction of **"Chain-of-Thought Prompting Elicits Reasoning in Large
Language Models"** (Wei et al., 2022). You type a reasoning problem; the app prompts the
**same** model two ways and streams both answers side by side so you can watch the
difference:

- **Standard prompting** — few-shot examples of `question → answer`. The model is asked
  for the answer only.
- **Chain-of-thought prompting** — the *same* few-shot examples, but each one now shows
  the intermediate reasoning: `question → reasoning steps → answer`.

Everything else (model, temperature, your question) is identical. The only change is
whether the examples demonstrate reasoning — which is exactly the paper's variable.

The frontend recreates the paper's Figure 1: two panels ("Standard" vs "Chain-of-Thought")
with the paper's colour language — blue for the question, pink for the answer-only output,
green for the reasoning. A verdict bar shows which prompt got it right.

> This is the paper's actual method: few-shot prompting of a large pretrained model, with
> **no fine-tuning**. Because chain-of-thought is an emergent ability of scale, you'll see
> the biggest gap on multi-step problems with a genuinely large model.

## Project structure

```
cot_app/
├── prompts.py        # the two prompt styles + few-shot exemplars (the paper's method)
├── llm.py            # streaming call to any OpenAI-compatible API (+ mock fallback)
├── server.py         # FastAPI: runs both prompts, streams them live over SSE
├── static/
│   └── index.html    # Figure-1 two-panel live comparison (vanilla JS)
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

### Add an API key

The app needs a large model to show the effect. The easiest option is **Groq** (free,
fast, hosts large Llama models):

1. Get a key at https://console.groq.com
2. Copy `.env.example` to `.env` and paste your key:

```
LLM_API_KEY=your_groq_api_key_here
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=llama-3.3-70b-versatile
```

Any OpenAI-compatible endpoint works (OpenAI, Together, OpenRouter…) — just change the
three variables. If model names have changed, pick a current large model from your
provider and set `LLM_MODEL`.

> **No key?** The app still runs in **mock mode**: it streams canned responses so you can
> see the interface. Mock mode is clearly labelled and does not actually reason.

## Run

```bash
uvicorn server:app --reload --port 8000
```

Open **http://localhost:8000**, type a problem (or pick a demo), and press *Run comparison*.

## How it maps to the paper

| Paper | Here |
|-------|------|
| Standard few-shot prompting (§1, Fig 1 left) | `build_prompt(q, "standard")` in `prompts.py` |
| Chain-of-thought prompting (§1, Fig 1 right) | `build_prompt(q, "cot")` in `prompts.py` |
| Few-shot exemplars (they use ~8) | `EXEMPLARS` — original grade-school problems in the paper's style |
| Math word problems (headline domain, §3) | the demo problems + anything you type |
| No fine-tuning, frozen model | a single streaming chat-completions call per prompt |

## How the live view works

`GET /ask?question=...` builds both prompts, calls the model once per prompt with
streaming enabled, and re-emits the token stream as **Server-Sent Events** tagged by
track (`standard` / `cot`). The frontend appends each chunk to the matching panel, then
extracts the final answer (`extract_answer`) and, for the built-in demo problems, checks
it against a known ground truth to show a ✓ / ✗ verdict. For your own problems there's no
ground truth, so it just shows both answers to compare.

## Try problems where reasoning matters

The effect is clearest on multi-step arithmetic — several operations chained together,
e.g. *"A theater has 18 rows of 22 seats. If 97 seats are already taken, how many empty
seats are there?"* Answer-only prompting tends to blurt a wrong number; chain-of-thought
works it out and lands on 299.
