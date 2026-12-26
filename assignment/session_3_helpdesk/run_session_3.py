"""Session 3 Runner — Executes Tasks 2, 3, 4, and 1 and saves all required artifacts."""

import csv
import re
from pathlib import Path

from helpdesk_bot import (
    CLASS_NAME,
    FACTS_TEXT,
    ask_safe,
    build_helpdesk_chain,
)

BASE_DIR = Path(__file__).resolve().parent

FIXED_10_QUESTIONS: list[tuple[str, bool]] = [
    ("What is the fee for the Data Science Bootcamp?", True),
    ("How much does Python Foundation cost and how long is it?", True),
    ("What is the fee for GenAI & LangChain Lab?", True),
    ("What are the timings for the morning batch?", True),
    ("When does the evening batch run?", True),
    ("What are the afternoon batch hours?", True),
    ("Does Apex Horizon Academy provide hostel rooms?", False),
    ("What is the refund percentage if I drop out after 10 days?", False),
    ("Who is the head faculty member for Python Foundation?", False),
    ("Is weekend parking free outside the campus?", False),
]


def extract_bot_answer(formatted_reply: str) -> str:
    """Strip 'Bot: ' prefix and trailing '(x.x s)' timing for CSV comparison."""
    text = formatted_reply.removeprefix("Bot: ").strip()
    return re.sub(r"\s*\(\d+\.\d+\s*s\)$", "", text).strip()


def run_first_run_txt() -> None:
    chain = build_helpdesk_chain(version="plain")
    questions = [
        "Which courses do you offer and what are their fees?",
        "What are your evening batch timings?",
        "How long is the GenAI & LangChain Lab course?",
    ]
    lines = ["=== Session 3 - Task 2: Helpdesk First Run (3 Questions) ===", ""]
    for q in questions:
        reply = ask_safe(q, chain)
        lines.append(f"You: {q}")
        lines.append(reply + "\n")
    (BASE_DIR / "helpdesk_first_run.txt").write_text("\n".join(lines), encoding="utf-8")
    print("Saved helpdesk_first_run.txt")


def run_10_questions(version: str, out_csv: Path) -> list[dict]:
    chain = build_helpdesk_chain(version=version)
    rows = []
    for q, is_answerable in FIXED_10_QUESTIONS:
        formatted = ask_safe(q, chain)
        ans = extract_bot_answer(formatted)
        if "could not reach the model" in ans.lower():
            from_facts = "N"
        elif is_answerable:
            from_facts = "Y" if "please call the office" not in ans.lower() else "N"
        else:
            from_facts = "Y" if "please call the office" in ans.lower() else "N"
        rows.append(
            {
                "question": q,
                "answer": ans,
                "answered_from_facts": from_facts,
            }
        )
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "answer", "answered_from_facts"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {out_csv.name}")
    return rows


def run_edge_tests() -> None:
    valid_chain = build_helpdesk_chain(version="v2")
    broken_chain = build_helpdesk_chain(version="v2", api_key_override="INVALID_TEST_KEY_000")

    cases = [
        ("Edge 1: Empty string", "", valid_chain),
        ("Edge 2: Whitespace only", "     ", valid_chain),
        ("Edge 3: Over 300 characters", "Please tell me all details about your courses " * 8, valid_chain),
        ("Edge 4: Invalid API key / model error", "What is the fee for Python Foundation?", broken_chain),
        ("Edge 5: Valid normal query", "When is the morning batch?", valid_chain),
    ]
    lines = ["=== Session 3 - Task 4: Helpdesk Edge-Case Tests ===", ""]
    for label, q, chain in cases:
        reply = ask_safe(q, chain)
        preview = q if len(q) <= 80 else q[:77] + "..."
        lines.append(f"[{label}] Input: {repr(preview)}")
        lines.append(reply + "\n")
    (BASE_DIR / "helpdesk_edge_tests.txt").write_text("\n".join(lines), encoding="utf-8")
    print("Saved helpdesk_edge_tests.txt")


def main() -> None:
    run_first_run_txt()
    v1_rows = run_10_questions("v1", BASE_DIR / "helpdesk_v1_log.csv")
    run_edge_tests()
    v2_rows = run_10_questions("v2", BASE_DIR / "helpdesk_v2_log.csv")

    v1_over_40 = sum(1 for r in v1_rows if len(r["answer"].split()) > 40)
    v2_over_40 = sum(1 for r in v2_rows if len(r["answer"].split()) > 40)
    v1_y = sum(1 for r in v1_rows if r["answered_from_facts"] == "Y")
    v2_y = sum(1 for r in v2_rows if r["answered_from_facts"] == "Y")

    table = (
        "\n=== Session 3 - Task 1: v1 vs v2 Comparison ===\n"
        f"{'Version':<10} | {'Answers > 40 words':<20} | {'Marked Y (out of 10)':<20}\n"
        + "-" * 56
        + "\n"
        + f"{'v1':<10} | {v1_over_40:<20} | {v1_y:<20}\n"
        + f"{'v2':<10} | {v2_over_40:<20} | {v2_y:<20}\n"
    )
    print(table)
    (BASE_DIR / "v1_vs_v2_comparison.txt").write_text(table.strip() + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
