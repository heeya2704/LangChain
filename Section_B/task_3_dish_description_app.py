"""Section B - Task 3: LLM-Powered Dish Description Generator (Streamlit UI)."""

import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

LENGTH_GUIDANCE = {
    "Short": "1-2 punchy sentences (about 15-25 words)",
    "Medium": "3-4 rich sentences (about 40-60 words)",
    "Long": "a vivid 5-6 sentence paragraph (about 80-110 words)",
}


def call_llm(prompt: str, temperature: float = 0.7) -> str:
    """Call Groq, OpenAI-compatible API, or local Ollama using environment variables only."""
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    if openai_key:
        from openai import OpenAI

        client = OpenAI(
            api_key=openai_key,
            base_url=os.getenv("OPENAI_BASE_URL") or None,
        )
        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        resp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        return (resp.choices[0].message.content or "").strip()

    if groq_key:
        from groq import Groq

        client = Groq(api_key=groq_key)
        model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        resp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        return (resp.choices[0].message.content or "").strip()

    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    resp = requests.post(
        f"{ollama_url}/api/generate",
        json={
            "model": ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


def build_dish_prompt(dish_name: str, cuisine_type: str, length_option: str) -> str:
    """Construct the structured menu-copy prompt and print it to terminal for debugging."""
    length_desc = LENGTH_GUIDANCE[length_option]
    prompt = (
        "You are a culinary copywriter for a food delivery platform.\n"
        f"Dish Name: {dish_name.strip()}\n"
        f"Cuisine Type: {cuisine_type.strip()}\n"
        f"Target Length: {length_option} ({length_desc})\n\n"
        "Instruction: Write an appetising, sensory-rich, customer-facing promotional "
        "description for this dish to appear on a food delivery menu. Highlight aroma, "
        "texture, and key flavours without inventing false discounts."
    )
    print("\n--- [DEBUG] Dish Description Prompt ---\n" + prompt + "\n")
    return prompt


def main() -> None:
    st.set_page_config(page_title="Dish Description Generator", page_icon="🍽️")
    st.title("Section B - Task 3: LLM Dish Description Generator")

    dish_name = st.text_input("Dish Name", value="Paneer Tikka Masala")
    cuisine_type = st.text_input("Cuisine Type", value="North Indian")
    length_option = st.selectbox("Description Length", options=["Short", "Medium", "Long"])

    if "dish_description" not in st.session_state:
        st.session_state.dish_description = ""

    col1, col2 = st.columns(2)
    generate_clicked = col1.button("Generate Description", type="primary")
    regenerate_clicked = col2.button("Regenerate")

    if generate_clicked or regenerate_clicked:
        if not dish_name.strip() or not cuisine_type.strip():
            st.warning("Please enter both Dish Name and Cuisine Type.")
        else:
            prompt = build_dish_prompt(dish_name, cuisine_type, length_option)
            with st.spinner("Generating description..."):
                try:
                    st.session_state.dish_description = call_llm(prompt)
                except Exception as exc:
                    st.error(f"LLM request failed: {exc}")

    if st.session_state.dish_description:
        with st.container(border=True):
            st.markdown(st.session_state.dish_description)
        st.caption(f"Character count: {len(st.session_state.dish_description)}")


if __name__ == "__main__":
    main()
