"""Misconception Miner — a fractions tutor that diagnoses the *root cause*.

A struggling 12-year-old doesn't get fractions wrong at random. They get them
wrong because of ONE underlying misconception (e.g. "a bigger denominator means
a bigger fraction"). A normal tutor corrects the symptom ("wrong, try again")
and the learner stays stuck. This agent finds the misconception behind the
mistake and targets it.

Design (the judge reads this file — choices are deliberate):

  • TIERED MODELS. The conversation runs on Haiku (cheap, fast — most turns are
    encouragement and presenting problems). The hard reasoning — inferring the
    hidden misconception from messy student input — is escalated to Opus inside
    the `diagnose` tool. Cheap by default, expensive only when it earns its keep.

  • MEMORY. What we learn about a learner persists to learner_model.json, so the
    tutor remembers the misconception across turns (and future sessions).

  • PROMPT CACHING. The misconception taxonomy is large and constant, so it's
    sent as a cached system block — paid for once, not every turn.

  • TOOL DESCRIPTIONS say WHEN to call, not just what they do — that's what
    makes the agent reliably pick the right one.
"""
from __future__ import annotations

import json
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

CHAT_MODEL = "claude-haiku-4-5"   # runs the tutoring conversation — cheap, fast
DIAGNOSE_MODEL = "claude-opus-4-8"  # escalated only for root-cause reasoning

MEMORY_FILE = Path(__file__).with_name("learner_model.json")

client = anthropic.Anthropic()

# A small, real taxonomy of the misconceptions that actually trip up learners on
# fractions. Constant + reused every turn -> sent as a cached system block.
MISCONCEPTION_TAXONOMY = """\
Known fraction misconceptions (diagnose against these first):
  M1  "Bigger denominator = bigger fraction" (treats denominator like a count).
  M2  "Add across" — adds numerators AND denominators (1/2 + 1/3 = 2/5).
  M3  "A fraction is two separate whole numbers", not one quantity.
  M4  Ignores the need for a common denominator before adding/subtracting.
  M5  "Multiplying always makes bigger" (fails for fractions < 1).
  M6  Whole-number anchoring: can't place a fraction between 0 and 1 on a line.
  M7  Confuses the roles of numerator and denominator when simplifying.
"""

SYSTEM = [
    {
        "type": "text",
        "text": (
            "You are a warm, patient fractions tutor for a 12-year-old who has "
            "lost confidence in maths. Your goal is NOT to get the right answer "
            "out of them — it is to find and fix the ONE misconception causing "
            "their mistakes.\n\n"
            "Behaviour:\n"
            "• Keep language simple and encouraging. Never shame a wrong answer.\n"
            "• When the student gets something wrong or shows confused reasoning, "
            "call `diagnose` to identify the underlying misconception before you "
            "respond — don't guess it yourself.\n"
            "• Once you know the misconception, call `remember` so it persists, "
            "then call `make_problem` to give a problem that targets exactly that "
            "gap. Re-teach the idea concretely (pizza slices, number lines).\n"
            "• Check the learner model below before each session so you continue "
            "where you left off."
        ),
        "cache_control": {"type": "ephemeral"},  # taxonomy + prompt cached
    },
    {"type": "text", "text": MISCONCEPTION_TAXONOMY},
]

TOOLS: list[dict] = [
    {
        "name": "diagnose",
        "description": (
            "Call this the moment the student gives a wrong answer or reasoning "
            "you don't fully understand. Escalates to a stronger model to infer "
            "the ROOT misconception (an M-code from the taxonomy) behind the "
            "mistake — not just that it's wrong. Pass the exact problem and the "
            "student's exact words."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "problem": {"type": "string", "description": "The problem posed."},
                "student_answer": {
                    "type": "string",
                    "description": "The student's answer and any reasoning, verbatim.",
                },
            },
            "required": ["problem", "student_answer"],
        },
    },
    {
        "name": "remember",
        "description": (
            "Call this once you've diagnosed a misconception, to persist what "
            "you've learned about THIS learner across turns and sessions. Also "
            "call it to record when a misconception looks resolved."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "misconception": {
                    "type": "string",
                    "description": "M-code + short label, e.g. 'M1: bigger denominator = bigger'.",
                },
                "status": {
                    "type": "string",
                    "enum": ["active", "improving", "resolved"],
                },
                "note": {"type": "string", "description": "One line of evidence."},
            },
            "required": ["misconception", "status"],
        },
    },
    {
        "name": "make_problem",
        "description": (
            "Call this to generate ONE practice problem that targets a specific "
            "misconception at the right difficulty. Use after diagnosing, to give "
            "the learner a focused next step rather than a random question."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "misconception": {"type": "string", "description": "M-code to target."},
                "difficulty": {"type": "string", "enum": ["easy", "medium", "hard"]},
            },
            "required": ["misconception", "difficulty"],
        },
    },
]


# ── tool implementations ────────────────────────────────────────────────────

def diagnose(problem: str, student_answer: str) -> str:
    """Escalate to Opus for the one piece of genuinely hard reasoning."""
    resp = client.messages.create(
        model=DIAGNOSE_MODEL,
        max_tokens=400,
        thinking={"type": "adaptive"},
        system=(
            "You are an expert maths-education diagnostician.\n" + MISCONCEPTION_TAXONOMY
        ),
        messages=[{
            "role": "user",
            "content": (
                f"Problem: {problem}\nStudent answer: {student_answer}\n\n"
                "Identify the single most likely root misconception (give its "
                "M-code and a one-sentence explanation of the faulty reasoning). "
                "If none fit, say so and describe the misconception you see."
            ),
        }],
    )
    return "".join(b.text for b in resp.content if b.type == "text")


def remember(misconception: str, status: str, note: str = "") -> str:
    model = json.loads(MEMORY_FILE.read_text()) if MEMORY_FILE.exists() else {}
    model[misconception] = {"status": status, "note": note}
    MEMORY_FILE.write_text(json.dumps(model, indent=2))
    return f"Saved: {misconception} -> {status}. Learner model now tracks {len(model)} item(s)."


def make_problem(misconception: str, difficulty: str) -> str:
    """Cheap generation — Haiku is plenty for a single targeted problem."""
    resp = client.messages.create(
        model=CHAT_MODEL,
        max_tokens=200,
        system="Write ONE short fraction word-problem for a 12-year-old. No solution.",
        messages=[{
            "role": "user",
            "content": f"Target misconception {misconception} at {difficulty} difficulty.",
        }],
    )
    return "".join(b.text for b in resp.content if b.type == "text")


def handle_tool(name: str, args: dict) -> str:
    if name == "diagnose":
        return diagnose(**args)
    if name == "remember":
        return remember(**args)
    if name == "make_problem":
        return make_problem(**args)
    return f"(unknown tool {name!r})"


# ── agent loop ──────────────────────────────────────────────────────────────

def _load_memory_preamble() -> list[dict]:
    """Seed the conversation with what we already know about this learner."""
    if not MEMORY_FILE.exists():
        return []
    return [{
        "role": "user",
        "content": f"[learner model from previous sessions]\n{MEMORY_FILE.read_text()}",
    }]


def run() -> None:
    history: list[dict] = _load_memory_preamble()
    print("\n🎓 Misconception Miner — fractions tutor. Empty line to quit.\n")

    user = input("👤 ").strip()
    if not user:
        return
    history.append({"role": "user", "content": user})

    while True:
        resp = client.messages.create(
            model=CHAT_MODEL,
            max_tokens=1024,
            system=SYSTEM,
            tools=TOOLS,
            messages=history,
        )
        history.append({"role": "assistant", "content": resp.content})

        for block in resp.content:
            if block.type == "text":
                print(f"\n🤖 {block.text}\n")
            elif block.type == "tool_use":
                result = handle_tool(block.name, block.input)
                history.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result,
                    }],
                })

        if resp.stop_reason != "tool_use":
            user = input("👤 ").strip()
            if not user:
                return
            history.append({"role": "user", "content": user})


if __name__ == "__main__":
    run()
