# Section D — Exact Prompt Given to the AI Tool

```text
Write a Python 3 script using LangChain's `ConversationChain` and `ConversationBufferMemory` for a food delivery order-tracking assistant.

Requirements:
1. Read order statuses from a local Python dictionary mapping order IDs (e.g. '#101', '#102') to statuses ('Preparing', 'Out for delivery', 'Delivered').
2. Use `ConversationBufferMemory` so follow-up questions like "What about order #102?" immediately after "#101" work seamlessly in context.
3. Run a terminal input loop until the user types 'quit', then print a summary showing how many unique order IDs were queried during the session.
```
