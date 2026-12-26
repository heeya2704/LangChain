"""Session 4 Runner — Executes Tasks 1, 2, 3, and 4 and writes all required outputs."""

import csv
from pathlib import Path

from fee_tool import calculate_fee
from helpdesk_bot import HelpdeskMemoryBot
from test_fee_tool import run_tests

BASE_DIR = Path(__file__).resolve().parent


def run_task_1_memory_chat() -> None:
    bot = HelpdeskMemoryBot(max_history_messages=6, use_fee_tool=False)
    turns = [
        "Which courses do you offer?",
        "Tell me about the Python Foundation morning batch timings.",
        "What about the evening batch?",
        "And its fee?",
    ]
    lines = ["=== Session 4 - Task 1: 4-Turn Windowed Memory Chat (Last 6 Messages) ===", ""]
    for idx, q in enumerate(turns, start=1):
        res = bot.ask(q)
        lines.append(f"Turn {idx} User: {q}")
        lines.append(f"Turn {idx} Bot:  {res['answer']}\n")
    (BASE_DIR / "memory_chat.txt").write_text("\n".join(lines), encoding="utf-8")
    print("Saved memory_chat.txt")


def run_task_2_memory_comparison() -> None:
    scripted_12_turns = [
        "My child is in class 9 and wants to join Python Foundation.",
        "What are the morning batch timings?",
        "What are the afternoon batch timings?",
        "When does the evening batch run?",
        "What is the duration of Data Science Bootcamp?",
        "What is the duration of GenAI & LangChain Lab?",
        "What is the monthly fee for Python Foundation?",
        "What is the monthly fee for Data Science Bootcamp?",
        "What is the monthly fee for GenAI & LangChain Lab?",
        "Are classes held on Saturday for the evening batch?",
        "How many total courses does Apex Horizon Academy offer?",
        "Which class is my child in?",
    ]

    comparison_rows = []
    for label, limit in (("last_6_messages", 6), ("full_history", None)):
        bot = HelpdeskMemoryBot(max_history_messages=limit, use_fee_tool=False)
        last_res = None
        for msg in scripted_12_turns:
            last_res = bot.ask(msg)
        ans = last_res["answer"]
        recalled = "Y" if ("9" in ans or "class 9" in ans.lower()) else "N"
        comparison_rows.append(
            {
                "memory_type": label,
                "recalled_class": recalled,
                "messages_sent_turn12": last_res["messages_sent"],
            }
        )
        print(
            f"[{label}] Turn-12 answer: {ans} | recalled={recalled} | "
            f"messages_sent_turn12={last_res['messages_sent']}"
        )

    out_csv = BASE_DIR / "memory_comparison.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["memory_type", "recalled_class", "messages_sent_turn12"]
        )
        writer.writeheader()
        writer.writerows(comparison_rows)
    print("Saved memory_comparison.csv")


def run_task_4_tool_chat() -> None:
    questions = [
        ("What is the total fee for Python Foundation for 2 months with 1 sibling enrolled?", calculate_fee("Python Foundation", 2, 1)),
        ("Calculate the fee for Data Science Bootcamp for 4 months with 1 sibling enrolled.", calculate_fee("Data Science Bootcamp", 4, 1)),
        ("How much will GenAI & LangChain Lab cost for 3 months with 0 siblings enrolled?", calculate_fee("GenAI & LangChain Lab", 3, 0)),
        ("What are the morning batch timings?", None),
        ("How long is the Python Foundation course?", None),
        ("Does the evening batch run on Saturdays?", None),
    ]

    rows = []
    for q, expected_total in questions:
        # Fresh bot per question so each fee calculation routes independently through the tool
        bot = HelpdeskMemoryBot(max_history_messages=6, use_fee_tool=True)
        res = bot.ask(q)
        ans = res["answer"]
        if expected_total is not None:
            digits_only = ans.replace(",", "")
            assert str(expected_total) in digits_only, (
                f"Expected fee {expected_total} in answer '{ans}'"
            )
            assert res["tool_called"] == "Y", f"Expected tool call for '{q}'"
        rows.append(
            {
                "question": q,
                "tool_called": res["tool_called"],
                "answer": ans,
            }
        )
        print(f"[tool={res['tool_called']}] {q} -> {ans}")

    out_csv = BASE_DIR / "tool_chat_log.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "tool_called", "answer"])
        writer.writeheader()
        writer.writerows(rows)
    print("Saved tool_chat_log.csv")


def main() -> None:
    run_tests()
    run_task_1_memory_chat()
    run_task_2_memory_comparison()
    run_task_4_tool_chat()


if __name__ == "__main__":
    main()
