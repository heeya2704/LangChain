"""Section B - Task 4: LangChain Food Order Assistant with Memory."""

import os
from dotenv import load_dotenv
from langchain_classic.chains import ConversationChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate

load_dotenv()

SYSTEM_PROMPT = """You are a friendly, helpful customer ordering assistant for QuickBite Food Delivery.
Whenever the user states their delivery address or dietary preferences, remember them accurately and reference them naturally in all later turns without asking the user to repeat them.
Keep responses concise, warm, and tailored to the user's saved context.

Current conversation:
{history}
User: {input}
QuickBite:"""


def get_llm():
    """Initialize ChatOpenAI, ChatGroq, or ChatOllama from environment variables."""
    if os.getenv("OPENAI_API_KEY", "").strip():
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0.0,
        )

    if os.getenv("GROQ_API_KEY", "").strip():
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
            temperature=0.0,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/") + "/v1",
        api_key="ollama",
        temperature=0.0,
    )


def build_assistant_chain() -> tuple[ConversationChain, ConversationBufferMemory]:
    """Attach ConversationBufferMemory to ConversationChain with matching memory_key."""
    memory = ConversationBufferMemory(memory_key="history", input_key="input")
    prompt = PromptTemplate(
        input_variables=["history", "input"],
        template=SYSTEM_PROMPT,
    )
    assert memory.memory_key in prompt.input_variables, (
        "memory_key must match the history placeholder in PromptTemplate!"
    )
    chain = ConversationChain(llm=get_llm(), memory=memory, prompt=prompt, verbose=False)
    return chain, memory


def main() -> None:
    print("=== Section B - Task 4: QuickBite LangChain Memory Assistant ===")
    print("Type 'exit' to finish and view turn count + full memory buffer.\n")

    chain, memory = build_assistant_chain()
    turns = 0

    while True:
        try:
            user_msg = input("User: ").strip()
        except EOFError:
            break

        if user_msg.lower() == "exit":
            break
        if not user_msg:
            print("QuickBite: Please type a message or 'exit'.")
            continue

        reply = chain.predict(input=user_msg).strip()
        turns += 1
        print(f"QuickBite: {reply}\n")

    print("\n=== Session Summary ===")
    print(f"Total turns completed: {turns}")
    print("\n=== Full Memory Buffer Dump ===")
    print(memory.buffer)


if __name__ == "__main__":
    main()
