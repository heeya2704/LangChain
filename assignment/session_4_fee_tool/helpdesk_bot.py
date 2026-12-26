"""Session 4 — Coaching Helpdesk Bot with Window/Full Memory and Custom Fee Tool."""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from fee_tool import MONTHLY_FEES_INR, calculate_fee_tool

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

CLASS_NAME = "Apex Horizon Academy"
FACTS = {
    "class_name": CLASS_NAME,
    "monthly_fees_inr": MONTHLY_FEES_INR,
    "courses": [
        {"course": "Data Science Bootcamp", "monthly_fee_inr": 7000, "duration": "16 weeks"},
        {"course": "Python Foundation", "monthly_fee_inr": 6000, "duration": "8 weeks"},
        {"course": "GenAI & LangChain Lab", "monthly_fee_inr": 7400, "duration": "10 weeks"},
    ],
    "batch_timings": {
        "morning_batch": "7:30 AM to 9:30 AM (Mon-Fri)",
        "afternoon_batch": "2:00 PM to 4:00 PM (Mon-Fri)",
        "evening_batch": "6:30 PM to 8:30 PM (Mon-Sat)",
    },
}


def get_chat_model():
    """Return a zero-temperature LangChain chat model using environment variables."""
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    if (provider == "gemini" or (not provider and gemini_key)) and gemini_key:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            google_api_key=gemini_key,
            temperature=0.0,
        )

    if groq_key:
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"),
            api_key=groq_key,
            temperature=0.0,
            max_retries=1,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/") + "/v1",
        api_key="ollama",
        temperature=0.0,
    )


class HelpdeskMemoryBot:
    """Conversational helpdesk supporting sliding-window or full history and optional fee tool."""

    def __init__(self, max_history_messages: int | None = 6, use_fee_tool: bool = False) -> None:
        self.max_history_messages = max_history_messages
        self.use_fee_tool = use_fee_tool
        self.history: list[HumanMessage | AIMessage] = []
        self.base_model = get_chat_model()
        self.model = (
            self.base_model.bind_tools([calculate_fee_tool])
            if use_fee_tool
            else self.base_model
        )

        extra_tool_rule = (
            "For ANY course fee calculation involving months or siblings, ALWAYS call "
            "`calculate_fee_tool` instead of doing mental arithmetic.\n"
            if use_fee_tool
            else ""
        )
        self.system_prompt = (
            f"You are the helpful CLI assistant for {CLASS_NAME}.\n"
            f"Facts:\n{json.dumps(FACTS, indent=2)}\n\n"
            f"{extra_tool_rule}"
            "Answer concisely and politely using the official facts AND any user details "
            "(such as their child's class or preferred course) present in the conversation history. "
            "Only say 'Please call the office.' if the answer is in NEITHER the facts NOR the visible conversation history."
        )

    def ask(self, user_text: str) -> dict:
        """Send trimmed or full history + current question and return answer, tool flag, msg count."""
        windowed = (
            self.history[-self.max_history_messages :]
            if self.max_history_messages is not None
            else list(self.history)
        )
        messages = [SystemMessage(content=self.system_prompt), *windowed, HumanMessage(content=user_text)]
        sent_count = len(messages)

        response = self.model.invoke(messages)
        tool_called = False

        if self.use_fee_tool and getattr(response, "tool_calls", None):
            tool_called = True
            follow_msgs = [*messages, response]
            for tc in response.tool_calls:
                if tc["name"] == "calculate_fee_tool":
                    out = calculate_fee_tool.invoke(tc["args"])
                    follow_msgs.append(ToolMessage(content=str(out), tool_call_id=tc["id"]))
            response = self.model.invoke(follow_msgs)

        answer = (response.content or "").strip()
        self.history.append(HumanMessage(content=user_text))
        self.history.append(AIMessage(content=answer))
        return {
            "answer": answer,
            "tool_called": "Y" if tool_called else "N",
            "messages_sent": sent_count,
        }


def main() -> None:
    print(f"=== {CLASS_NAME} Interactive Memory + Fee Tool Bot ===")
    print("Type 'exit' to quit.\n")
    bot = HelpdeskMemoryBot(max_history_messages=6, use_fee_tool=True)
    while True:
        try:
            q = input("You: ").strip()
        except EOFError:
            break
        if q.lower() == "exit":
            break
        if not q:
            continue
        res = bot.ask(q)
        print(f"Bot [tool={res['tool_called']}]: {res['answer']}\n")


if __name__ == "__main__":
    main()
