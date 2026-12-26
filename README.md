# M16-A1 Assessment — ML Deployment, Generative AI, Transformers & LLMs, and LangChain

**Program:** Data Science | **Assessment Code:** M16-A1 | **Stack:** Python 3

## Structure

- [Section_A_Concept_Application.md](Section_A_Concept_Application.md) — Short-paragraph (4–6 lines each) concept application answers for Scenarios S1–S6.
- [Section_B/](Section_B/) — Practical coding tasks:
  - `task_1_delivery_model.py` — Train `LinearRegression` (100+ rows), print test RMSE, save `delivery_model.joblib`, reload, and verify identical prediction (`PASS`/`FAIL`)
  - `task_2_flask_api.py` — Flask REST API loading `delivery_model.joblib` at startup with `POST /predict` (HTTP 200 & HTTP 400 validation)
  - `task_3_dish_description_app.py` — Streamlit Dish Description Generator (`Dish Name`, `Cuisine Type`, `Description Length`, `st.container()`, `st.spinner()`, character count, `Regenerate` button)
  - `task_4_memory_assistant.py` — QuickBite multi-turn `ConversationChain` + `ConversationBufferMemory` (5+ turns, `'exit'` summary, full memory dump)
- [Section_C/](Section_C/) — Mini Capstone Project (`quickbite_app.py`, `menu_items.json`) — Streamlit QuickBite AI assistant integrating sidebar profile, `get_delivery_estimate` Flask tool, JSON menu search, few-shot system prompt, chat-bubble UI, and `Clear Chat`.
- [Section_D/](Section_D/) — AI-Augmented Learning (`prompt_used.md`, `ai_original_tracker.py`, `corrected_tracker.py`, `debug_note.md`).
- [outputs/](outputs/) — Captured console outputs, curl/API validation outputs, and PNG screenshots for every task.
