"""Section D (Step 2) — Debugged & Corrected Order-Tracking Assistant."""

import os
import re
from dotenv import load_dotenv
from langchain_classic.chains import ConversationChain  # FIX 1: Import valid ConversationChain from langchain_classic
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate

load_dotenv()

ORDER_STATUSES: dict[str, str] = {
    "#101": "Preparing",
    "#102": "Out for delivery",
    "#103": "Delivered",
    "#104": "Ready for pickup",
}


def get_llm():
    """Load ChatOpenAI, ChatGroq, or local Ollama from environment variables."""
    if os.getenv("OPENAI_API_KEY", "").strip():
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.0)

    if os.getenv("GROQ_API_KEY", "").strip():
        from langchain_groq import ChatGroq

        return ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), temperature=0.0)

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/") + "/v1",
        api_key="ollama",
        temperature=0.0,
    )


def main() -> None:
    print("=== Section D (Corrected) — QuickBite Order-Tracking Assistant ===")
    print("Known sample IDs: #101, #102, #103, #104. Type 'quit' to exit.\n")

    # FIX 2: Align memory_key='history' and input_key='input' with PromptTemplate variables
    memory = ConversationBufferMemory(memory_key="history", input_key="input")
    # FIX 3: Include {history} in the prompt template so follow-up turns preserve context
    prompt = PromptTemplate(
        input_variables=["history", "input"],
        template=(
            "You are a concise QuickBite order-tracking assistant.\n"
            "Use the conversation history and the live lookup note provided in the user input "
            "to answer follow-up questions in context without re-asking for already given details.\n\n"
            "Conversation history:\n{history}\n"
            "User: {input}\n"
            "Assistant:"
        ),
    )
    chain = ConversationChain(llm=get_llm(), memory=memory, prompt=prompt, verbose=False)

    # FIX 4: Track unique order IDs in a set rather than a duplicate-allowing list
    unique_order_ids: set[str] = set()
    last_order_id: str | None = None

    while True:
        try:
            raw_query = input("User: ")
        except EOFError:
            break

        # FIX 5: Strip whitespace and normalize case before checking 'quit' or blank input
        query = raw_query.strip()
        if query.lower() == "quit":
            break
        if not query:
            print("Assistant: Please enter an order question or type 'quit'.")
            continue

        # FIX 6: Extract order ID safely with regex and handle missing IDs without KeyError
        matches = re.findall(r"#\d+", query)
        lookup_notes = []
        if matches:
            for oid in matches:
                last_order_id = oid
                if oid in ORDER_STATUSES:
                    unique_order_ids.add(oid)
                    lookup_notes.append(f"{oid} -> {ORDER_STATUSES[oid]}")
                else:
                    lookup_notes.append(f"{oid} -> Not found in order database")
        elif last_order_id:
            status_val = ORDER_STATUSES.get(last_order_id, "Not found in order database")
            lookup_notes.append(f"Current context order {last_order_id} -> {status_val}")
        else:
            lookup_notes.append("No order ID mentioned yet")

        enriched_input = f"{query} [Live Lookup: {'; '.join(lookup_notes)}]"
        reply = chain.predict(input=enriched_input).strip()
        print(f"Assistant: {reply}\n")

    print("\n=== Session Summary ===")
    print(f"Unique valid order IDs queried: {len(unique_order_ids)} ({sorted(unique_order_ids)})")


if __name__ == "__main__":
    main()
