"""Section D (Step 1) — Original AI-Generated Order Tracker (Contains Intentional Bugs)."""

import os
from langchain.chains import ConversationalChain  # BUG 1: Wrong/non-existent class name in LangChain
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

ORDER_STATUSES = {
    "#101": "Preparing",
    "#102": "Out for delivery",
    "#103": "Delivered",
}

# BUG 2: memory_key='chat_history' does NOT match '{history}' in the prompt template below (causes ValueError)
memory = ConversationBufferMemory(memory_key="chat_history")

# BUG 3: Prompt template omits '{history}', so prior turns are never injected even if memory_key matched
prompt = PromptTemplate(
    input_variables=["input"],
    template="You are an order-tracking bot. Answer the user: {input}",
)

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.0)
chain = ConversationalChain(llm=llm, memory=memory, prompt=prompt)

queried_ids = []
while True:
    query = input("Ask about an order: ")
    # BUG 4: No .strip().lower(), so ' quit ' fails to exit
    if query == "quit":
        break

    # BUG 5: Direct dict indexing crashes with KeyError if order ID is not in ORDER_STATUSES
    order_id = "#" + query.split("#")[1].split()[0]
    status = ORDER_STATUSES[order_id]
    queried_ids.append(order_id)  # BUG 6: List instead of set counts duplicates rather than unique IDs

    response = chain.predict(input=f"{query} (Status: {status})")
    print("Assistant:", response)

print("Orders queried:", len(queried_ids))
