"""Section C — Mini Capstone Project: QuickBite AI — Intelligent Food Delivery Assistant."""

import html
import json
import os
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
MENU_PATH = BASE_DIR / "menu_items.json"
FLASK_PREDICT_URL = os.getenv("QUICKBITE_FLASK_URL", "http://127.0.0.1:5000/predict")

FEW_SHOT_SYSTEM_PROMPT = """You are QuickBite AI, a crisp, friendly food delivery assistant for QuickBite.
Follow these rules strictly:
1. Always honour the user's saved Delivery Address and Dietary Preference from the profile context.
2. When recommending food, recommend ONLY from the matching Menu Search Results provided in context (include dish name, cuisine, and price in Rs).
3. When the user asks how long their delivery will take, ETA, or delivery time, ALWAYS call the `get_delivery_estimate` tool first and report its result clearly.
4. Keep replies concise (2-4 sentences).

Few-shot examples of ideal tone, brevity, and format:
Example 1:
User: Suggest a vegetarian dinner option.
QuickBite AI: Based on your Vegetarian preference, I recommend **Paneer Tikka Masala Bowl** (North Indian, Rs 280) or **Dal Makhani & Garlic Naan Combo** (North Indian, Rs 250). Would you like me to estimate delivery time to your saved address?

Example 2:
User: How long will 4 items take from 5 km away if it is raining?
QuickBite AI: [Calls get_delivery_estimate(distance_km=5.0, num_items=4, rain_flag=1)]
Your 4-item order from 5.0 km away in rainy weather has an estimated delivery time of **38.5 minutes** to your saved address.
"""


def load_menu_items() -> list[dict]:
    """Load menu items JSON from disk."""
    return json.loads(MENU_PATH.read_text(encoding="utf-8"))


def search_menu(
    query: str,
    dietary_pref: str,
    menu_items: list[dict],
    top_k: int = 3,
) -> list[dict]:
    """Filter menu items by dietary preference and cuisine keywords, returning top-k matches."""
    q_lower = query.lower()
    filtered = menu_items
    if dietary_pref == "Vegetarian":
        filtered = [item for item in filtered if item.get("veg") is True]
    elif dietary_pref == "Non-Vegetarian":
        filtered = [item for item in filtered if item.get("veg") is False]

    cuisines = {item["cuisine"].lower() for item in menu_items}
    matched_cuisines = [c for c in cuisines if c in q_lower]
    if matched_cuisines:
        cuisine_hits = [
            item for item in filtered if item["cuisine"].lower() in matched_cuisines
        ]
        if cuisine_hits:
            filtered = cuisine_hits

    # Rank by keyword overlap against dish name + description + cuisine
    q_words = set(q_lower.split())
    scored = []
    for idx, item in enumerate(filtered):
        haystack = f"{item['name']} {item['cuisine']} {item['description']}".lower()
        score = sum(1 for w in q_words if len(w) > 2 and w in haystack)
        scored.append((score, -idx, item))
    scored.sort(reverse=True)
    return [entry[2] for entry in scored[:top_k]]


@tool
def get_delivery_estimate(distance_km: float, num_items: int, weather: str = "clear") -> str:
    """Estimate food delivery time in minutes by calling the local Flask /predict API.

    Args:
        distance_km: Delivery distance in kilometers (e.g. 5.5).
        num_items: Number of food items in the order (e.g. 3).
        weather: Weather condition such as 'rain', 'rainy', or 'clear'.
    """
    rain_flag = 1 if any(w in weather.lower() for w in ("rain", "storm", "wet")) else 0
    try:
        resp = requests.post(
            FLASK_PREDICT_URL,
            json={
                "distance_km": float(distance_km),
                "num_items": int(num_items),
                "rain_flag": rain_flag,
            },
            timeout=5,
        )
        if resp.status_code == 200:
            eta = resp.json()["predicted_delivery_time_min"]
            weather_label = "rainy weather" if rain_flag else "clear weather"
            return (
                f"Estimated delivery time is {eta:.1f} minutes for {num_items} item(s) "
                f"across {distance_km} km in {weather_label}."
            )
        return f"Delivery estimate API returned HTTP {resp.status_code}: {resp.text}"
    except Exception as exc:
        return (
            f"Could not reach the Flask /predict API at {FLASK_PREDICT_URL} ({exc}). "
            "Start Section_B/task_2_flask_api.py first."
        )


def get_chat_llm():
    """Initialize a tool-capable LangChain chat model from environment variables."""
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


def run_quickbite_turn(
    user_query: str,
    address: str,
    dietary_pref: str,
    memory: ConversationBufferMemory,
    menu_items: list[dict],
) -> tuple[str, list[dict]]:
    """Run one QuickBite turn with profile context, menu search, memory, and tool calling."""
    top_menu = search_menu(user_query, dietary_pref, menu_items, top_k=3)
    menu_lines = "\n".join(
        f"- {m['name']} ({m['cuisine']}, Rs {m['price']}, {'Veg' if m['veg'] else 'Non-Veg'}): {m['description']}"
        for m in top_menu
    ) or "- No exact menu match found."

    system_context = (
        f"{FEW_SHOT_SYSTEM_PROMPT}\n\n"
        f"Customer Profile:\n- Delivery Address: {address}\n- Dietary Preference: {dietary_pref}\n\n"
        f"Top Matching Menu Search Results:\n{menu_lines}\n\n"
        f"Conversation History:\n{memory.buffer}"
    )

    llm = get_chat_llm().bind_tools([get_delivery_estimate])
    messages = [SystemMessage(content=system_context), HumanMessage(content=user_query)]
    ai_msg = llm.invoke(messages)

    if getattr(ai_msg, "tool_calls", None):
        messages.append(ai_msg)
        for tc in ai_msg.tool_calls:
            if tc["name"] == "get_delivery_estimate":
                tool_result = get_delivery_estimate.invoke(tc["args"])
                messages.append(ToolMessage(content=str(tool_result), tool_call_id=tc["id"]))
        ai_msg = llm.invoke(messages)

    reply_text = (ai_msg.content or "").strip()
    memory.save_context({"input": user_query}, {"output": reply_text})
    return reply_text, top_menu


def render_chat_bubble(role: str, content: str) -> None:
    """Render right-aligned user bubbles and left-aligned assistant bubbles."""
    safe_html = html.escape(content).replace("\n", "<br>")
    if role == "user":
        st.markdown(
            f"""
            <div style="display:flex; justify-content:flex-end; margin:8px 0;">
              <div style="background:#1f6feb; color:#ffffff; padding:10px 14px; border-radius:16px 16px 4px 16px; max-width:75%;">
                <b>You:</b><br>{safe_html}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div style="display:flex; justify-content:flex-start; margin:8px 0;">
              <div style="background:#262730; color:#f0f2f6; padding:10px 14px; border-radius:16px 16px 16px 4px; max-width:75%; border:1px solid #3c3f4a;">
                <b>QuickBite AI:</b><br>{safe_html}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(page_title="QuickBite AI Assistant", page_icon="🛵")
    st.title("QuickBite AI — Intelligent Food Delivery Assistant")

    if "lc_memory" not in st.session_state:
        st.session_state.lc_memory = ConversationBufferMemory(memory_key="history")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    with st.sidebar:
        st.header("Customer Profile")
        address = st.text_input(
            "Delivery Address",
            value=st.session_state.get("saved_address", "42 MG Road, Indiranagar"),
            key="saved_address",
        )
        dietary_pref = st.selectbox(
            "Dietary Preference",
            options=["Vegetarian", "Non-Vegetarian", "Any"],
            key="saved_dietary",
        )
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.lc_memory.clear()
            st.session_state.chat_history = []
            st.rerun()

    menu_items = load_menu_items()

    for msg in st.session_state.chat_history:
        render_chat_bubble(msg["role"], msg["content"])

    if user_prompt := st.chat_input("Ask for menu recommendations or delivery time estimates..."):
        st.session_state.chat_history.append({"role": "user", "content": user_prompt})
        render_chat_bubble("user", user_prompt)

        with st.spinner("QuickBite AI is thinking..."):
            try:
                reply, _ = run_quickbite_turn(
                    user_prompt,
                    address or "Not provided",
                    dietary_pref,
                    st.session_state.lc_memory,
                    menu_items,
                )
            except Exception as exc:
                reply = f"Unable to process request: {exc}"

        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        render_chat_bubble("assistant", reply)


if __name__ == "__main__":
    main()
