"""Session 1 - Task 1: Direct LLM API calls with hand-built f-string prompts."""

import os
from pathlib import Path
import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

PRODUCTS = [
    {"name": "Narmada Sharbati Atta", "price_inr": 245, "pack_size": "5 kg"},
    {"name": "Kaveri Cold-Pressed Groundnut Oil", "price_inr": 290, "pack_size": "1 litre"},
    {"name": "Deccan Heritage Poha", "price_inr": 64, "pack_size": "500 g"},
    {"name": "Vindhya Forest Wild Honey", "price_inr": 320, "pack_size": "250 g"},
    {"name": "Satpura Spiced Masala Chai", "price_inr": 155, "pack_size": "250 g"},
]

OUT_PATH = Path(__file__).resolve().parent / "direct_outputs.txt"


def call_model_direct(prompt: str, temperature: float = 0.0) -> str:
    """Call Gemini free tier, local Ollama (1B-4B), or Groq directly without LangChain."""
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    if (provider == "gemini" or (not provider and gemini_key)) and gemini_key:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=gemini_key)
        model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature),
        )
        return (resp.text or "").strip()

    if provider == "ollama" or (not gemini_key and not groq_key):
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        model_name = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
        resp = requests.post(
            f"{base_url}/api/generate",
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": temperature},
            },
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()

    if groq_key:
        from groq import Groq

        client = Groq(api_key=groq_key)
        model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        comp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        return (comp.choices[0].message.content or "").strip()

    raise RuntimeError("Configure GEMINI_API_KEY, Ollama, or GROQ_API_KEY in environment.")


def main() -> None:
    print("=== Session 1 - Task 1: Direct Kirana Shelf Descriptions ===\n")
    blocks: list[str] = []

    for idx, prod in enumerate(PRODUCTS, start=1):
        prompt = (
            f"Write a crisp shelf description of about 20 words for this Indian kirana store product:\n"
            f"Product: {prod['name']}\n"
            f"Price: Rs {prod['price_inr']}\n"
            f"Pack Size: {prod['pack_size']}\n"
            f"Return only the shelf description."
        )
        reply = call_model_direct(prompt, temperature=0.0)
        block = (
            f"--- Product {idx}: {prod['name']} ---\n"
            f"PROMPT:\n{prompt}\n\n"
            f"REPLY ({len(reply.split())} words):\n{reply}\n"
        )
        print(block)
        blocks.append(block)

    OUT_PATH.write_text("\n".join(blocks), encoding="utf-8")
    print(f"Saved all 5 prompts and replies to {OUT_PATH}")


if __name__ == "__main__":
    main()
