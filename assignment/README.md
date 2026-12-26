# LangChain & GenAI Assignment (Sessions 1–5)

Implemented in the same architecture as the LangChain M16-A1 Assessment under `C:\Users\heeya\OneDrive\Documents\TOPS\LangChain\assignment`.

## Folder Structure

- [session_1_kirana/](session_1_kirana/) — Direct LLM calls, `PromptTemplate` previews, LCEL `|` chains, and two-step shelf-label generation (`kirana_direct_call.py`, `kirana_chain.ipynb`, `kirana_labels.csv`).
- [session_2_society/](session_2_society/) — Custom housing-society tools (`society_tools.py`), tool-calling agent (`society_agent.ipynb`), trace evaluation (`agent_trace.csv`), and multi-turn agent memory (`agent_memory_chat.txt`).
- [session_3_helpdesk/](session_3_helpdesk/) — CLI coaching helpdesk chatbot (`helpdesk_bot.py`) with v1/v2 system prompt strictness, edge-case hardening, latency timing, and v1-vs-v2 evaluation logs.
- [session_4_fee_tool/](session_4_fee_tool/) — Window vs. full conversation memory comparison (`memory_comparison.csv`), deterministic `calculate_fee` arithmetic (`fee_tool.py`, `test_fee_tool.py`), and tool-connected helpdesk bot (`tool_chat_log.csv`).
- [session_5_rag_app/](session_5_rag_app/) — 600–800 word prospectus (`coaching_prospectus.txt`), ChromaDB `chroma_store/`, retrieval benchmark (`retrieval_check.csv`), RAG notebook (`rag_helpdesk.ipynb`), and Streamlit app (`helpdesk_app.py`, `helpdesk_app.png`).
- [outputs/](outputs/) — Captured verification logs and screenshots across all sessions.
