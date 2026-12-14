from ollama import Client

import src.config
CHAT_MODEL = src.config.CHAT_MODEL

client = Client(host="http://localhost:11434")


REWRITE_SYSTEM_PROMPT = (
    "You are a query rewriter for a RAG system. "
    "Rewrite the user's latest question into a standalone, clear search query "
    "using the conversation history if needed. "
    "Output ONLY the rewritten query—no explanations, no quotes, no preamble."
)

def re_write(query: str, messages: list[dict] = None):
    recent_messages =  (messages or [])[-6:]

    recent_text = "\n".join(
        f"{m["role"]} : {m["content"]}"
        for m in recent_messages
        if m["role"] in ("user", "assistant")
    )

    context = (
        f"Conversation history:\n{recent_text}\n\n"
        f"Lastest question: {query}"
        if recent_text
        else f"Question: {query}"
    )

    prompt = [
        {"role" : "system", "content" : REWRITE_SYSTEM_PROMPT},
        {"role" : "user", "content" : context}
    ]


    response = client.chat(
        model=CHAT_MODEL,
        messages=prompt,
        stream=False,
        think = False,
        options = {
            "temperature" : 0.0
        }
    )
    new_query = (response.message.content or "").strip()
    return new_query or query