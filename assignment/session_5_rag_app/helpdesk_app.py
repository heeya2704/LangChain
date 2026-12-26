"""Session 5 - Task 4: Streamlit Prospectus RAG Chat App."""

import streamlit as st

from rag_shared import (
    ask_prospectus_rag,
    build_rag_chain,
    get_prospectus_collection,
)


@st.cache_resource
def load_rag_resources():
    """Load persistent ChromaDB collection and RAG chain once per Streamlit session."""
    collection = get_prospectus_collection()
    chain = build_rag_chain()
    return collection, chain


def main() -> None:
    st.set_page_config(page_title="Apex Horizon Academy — RAG Helpdesk", page_icon="🎓")
    st.title("Apex Horizon Academy — Prospectus Helpdesk")
    st.caption("Ask any question about courses, fees, discounts, timings, attendance, or refunds.")

    collection, rag_chain = load_rag_resources()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("chunks"):
                with st.expander("Retrieved Context Chunks"):
                    for cid, chunk_text in zip(msg["chunk_ids"], msg["chunks"]):
                        st.markdown(f"**{cid}**\n\n{chunk_text}")

    if prompt := st.chat_input("Ask a question from the student prospectus..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching prospectus..."):
                res = ask_prospectus_rag(
                    prompt, collection=collection, rag_chain=rag_chain, k=3
                )
            st.markdown(res["answer"])
            with st.expander("Retrieved Context Chunks"):
                for cid, chunk_text in zip(res["chunk_ids"], res["chunks"]):
                    st.markdown(f"**{cid}**\n\n{chunk_text}")

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": res["answer"],
                "chunk_ids": res["chunk_ids"],
                "chunks": res["chunks"],
            }
        )


if __name__ == "__main__":
    main()
