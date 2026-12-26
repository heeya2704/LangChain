"""Session 3 — Coaching Class Helpdesk Bot (v1, v2 tightened, and safe edge-case handling)."""

import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

CLASS_NAME = "Apex Horizon Academy"

# Fixed coaching-class facts dictionary (3 courses with fee_inr and 3 batch timings)
FACTS: dict = {
    "class_name": CLASS_NAME,
    "courses": [
        {"course": "Data Science Bootcamp", "fee_inr": 28000, "duration": "16 weeks"},
        {"course": "Python Foundation", "fee_inr": 12000, "duration": "8 weeks"},
        {"course": "GenAI & LangChain Lab", "fee_inr": 18500, "duration": "10 weeks"},
    ],
    "batch_timings": {
        "morning_batch": "7:30 AM to 9:30 AM (Mon-Fri)",
        "afternoon_batch": "2:00 PM to 4:00 PM (Mon-Fri)",
        "evening_batch": "6:30 PM to 8:30 PM (Mon-Sat)",
    },
}

FACTS_TEXT = json.dumps(FACTS, indent=2)


def get_chat_model(api_key_override: str | None = None):
    """Return a zero-temperature LangChain chat model reading keys from env vars."""
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    env_gemini = os.getenv("GEMINI_API_KEY", "").strip()
    env_groq = os.getenv("GROQ_API_KEY", "").strip()

    if provider == "gemini" or (not provider and env_gemini):
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            google_api_key=api_key_override if api_key_override is not None else env_gemini,
            temperature=0.0,
        )

    if provider == "groq" or env_groq:
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
            api_key=api_key_override if api_key_override is not None else env_groq,
            temperature=0.0,
            max_retries=5,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/") + "/v1",
        api_key=api_key_override or "ollama",
        temperature=0.0,
    )


def build_helpdesk_chain(version: str = "v2", api_key_override: str | None = None):
    """Build the LangChain helpdesk chain for 'plain', 'v1', or 'v2' prompt modes."""
    if version == "plain":
        prompt = ChatPromptTemplate.from_template(
            "You are a helpful assistant for {class_name}.\n"
            "Facts:\n{facts}\n\n"
            "Question: {question}\nAnswer:"
        )
    elif version == "v1":
        system_msg = (
            "You are the official helpdesk assistant for {class_name}.\n"
            "Use ONLY the following official facts:\n{facts}\n\n"
            "Rule: Answer only from the facts, otherwise say: Please call the office.\n"
            "Important reminder: Answer only from the facts, otherwise say: Please call the office."
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_msg),
            ("human", "{question}"),
        ])
    elif version == "v2":
        system_msg = (
            "You are the official helpdesk assistant for {class_name}.\n"
            "Use ONLY the following official facts:\n{facts}\n\n"
            "Strict rules:\n"
            "1. Keep every answer strictly under 40 words.\n"
            "2. Always write fees using 'Rs' (for example, Rs 28,000).\n"
            "3. End every reply with one brief polite closing line (for example, 'Happy to help!').\n"
            "4. Answer only from the facts, otherwise say: Please call the office. Happy to help!\n"
            "Reminder: Answer only from the facts, otherwise say: Please call the office."
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_msg),
            ("human", "{question}"),
        ])
    else:
        raise ValueError(f"Unknown version '{version}'.")

    model = get_chat_model(api_key_override=api_key_override)
    return prompt | model | StrOutputParser()


def ask_safe(question: str, chain) -> str:
    """Validate user input, handle model/network errors cleanly, and return timed reply."""
    t0 = time.perf_counter()
    cleaned = question.strip() if isinstance(question, str) else ""

    if not cleaned:
        elapsed = time.perf_counter() - t0
        return f"Bot: Please enter a non-empty question. ({elapsed:.1f} s)"

    if len(cleaned) > 300:
        elapsed = time.perf_counter() - t0
        return (
            f"Bot: Your question is {len(cleaned)} characters; please keep it within 300 characters. "
            f"({elapsed:.1f} s)"
        )

    try:
        answer = chain.invoke(
            {"class_name": CLASS_NAME, "facts": FACTS_TEXT, "question": cleaned}
        ).strip()
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        return (
            f"Bot: Sorry, I could not reach the model right now ({type(exc).__name__}). "
            f"Please call the office or try again later. ({elapsed:.1f} s)"
        )

    elapsed = time.perf_counter() - t0
    return f"Bot: {answer} ({elapsed:.1f} s)"


def main() -> None:
    print(f"=== {CLASS_NAME} Helpdesk CLI Bot ===")
    print("Type 'exit' to quit.\n")
    chain = build_helpdesk_chain(version="v2")

    while True:
        try:
            user_q = input("You: ")
        except EOFError:
            break
        if user_q.strip().lower() == "exit":
            print("Bot: Thank you for visiting Apex Horizon Academy. Goodbye!")
            break
        print(ask_safe(user_q, chain))


if __name__ == "__main__":
    main()
