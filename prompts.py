"""
Chain-of-Thought Prompting Elicits Reasoning in Large Language Models
Wei et al., 2022 (https://arxiv.org/abs/2201.11903)

This file holds the two prompt styles the paper compares. Both use the SAME
few-shot exemplars structurally; the only difference is whether each exemplar's
answer includes the intermediate reasoning steps (the "chain of thought").

  - STANDARD  : exemplars are  <question> -> "The answer is X."
  - CHAIN OF THOUGHT : exemplars are <question> -> "<reasoning steps>. The answer is X."

The exemplars below are original grade-school math word problems written in the
style of the paper's Appendix. The paper's headline domain is math word problems
(GSM8K etc.), which is where the standard-vs-CoT gap is largest and easiest to see.
"""

import re

# Each exemplar: (question, short_answer, chain_of_thought)
EXEMPLARS = [
    (
        "There are 5 buses at the depot. Each bus carries 12 crates and each crate "
        "holds 8 bottles. How many bottles are at the depot in total?",
        "480",
        "Each bus carries 12 crates, and each crate holds 8 bottles, so one bus holds "
        "12 x 8 = 96 bottles. There are 5 buses, so 5 x 96 = 480 bottles.",
    ),
    (
        "A baker had 3 trays of 24 muffins. She sold 40 muffins in the morning and "
        "18 in the afternoon. How many muffins are left?",
        "14",
        "She started with 3 x 24 = 72 muffins. She sold 40 + 18 = 58 muffins. "
        "So 72 - 58 = 14 muffins are left.",
    ),
    (
        "Liam saves $7 each week. After 9 weeks he spends $22 on a book. "
        "How much money does he have left?",
        "41",
        "In 9 weeks he saves 9 x 7 = 63 dollars. After spending 22 dollars he has "
        "63 - 22 = 41 dollars.",
    ),
    (
        "A classroom has 6 rows with 4 desks each. Two desks are broken and removed. "
        "If 3 students share each remaining desk, how many students can be seated?",
        "66",
        "There are 6 x 4 = 24 desks. Removing 2 leaves 24 - 2 = 22 desks. "
        "With 3 students per desk that seats 22 x 3 = 66 students.",
    ),
    (
        "Maria picks 15 apples on Monday and twice as many on Tuesday. She uses 12 to "
        "bake a pie. How many apples does she have now?",
        "33",
        "On Tuesday she picks 2 x 15 = 30 apples. In total she picks 15 + 30 = 45 apples. "
        "After using 12 she has 45 - 12 = 33 apples.",
    ),
]

# A few ready-made problems with known answers, so the UI can show a right/wrong verdict.
DEMO_PROBLEMS = [
    {
        "q": "Roger has 5 tennis balls. He buys 2 more cans of tennis balls. "
             "Each can has 3 tennis balls. How many tennis balls does he have now?",
        "answer": "11",
    },
    {
        "q": "A theater has 18 rows of 22 seats. If 97 seats are already taken, "
             "how many empty seats are there?",
        "answer": "299",
    },
    {
        "q": "Sam buys 4 packs of pencils with 15 pencils each. He gives 9 to each of "
             "his 3 friends. How many pencils does he keep?",
        "answer": "33",
    },
    {
        "q": "A tank holds 240 liters. It drains 8 liters per minute for 6 minutes, "
             "then is refilled with 35 liters. How many liters are in the tank?",
        "answer": "227",
    },
]

STANDARD_INSTRUCTION = (
    "Answer each math word problem. Give ONLY the final answer after 'The answer is', "
    "with no explanation."
)

COT_INSTRUCTION = (
    "Answer each math word problem. Think step by step, showing your reasoning, "
    "then give the final answer after 'The answer is'."
)


def _standard_block(q, short, _cot):
    return f"Q: {q}\nA: The answer is {short}."


def _cot_block(q, short, cot):
    return f"Q: {q}\nA: {cot} The answer is {short}."


def build_prompt(question: str, mode: str) -> str:
    """Assemble a full few-shot prompt. mode is 'standard' or 'cot'."""
    if mode == "standard":
        instruction, fmt = STANDARD_INSTRUCTION, _standard_block
    elif mode == "cot":
        instruction, fmt = COT_INSTRUCTION, _cot_block
    else:
        raise ValueError(mode)
    blocks = [fmt(q, s, c) for (q, s, c) in EXEMPLARS]
    shots = "\n\n".join(blocks)
    return f"{instruction}\n\n{shots}\n\nQ: {question.strip()}\nA:"


def extract_answer(text: str):
    """Pull the final answer out of a model completion."""
    if not text:
        return None
    m = re.findall(r"answer is\s*:?\s*\$?(-?[\d,]+(?:\.\d+)?)", text, flags=re.I)
    if m:
        return m[-1].replace(",", "").rstrip(".")
    # fallback: last number anywhere
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


def answers_match(a, b) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return str(a).strip().lower() == str(b).strip().lower()
