from ollama import Client
from pathlib import Path
import numpy as np

from embeder import retrieve, index_folder

import config
CHAT_MODEL = config.CHAT_MODEL
EMBED_MODEL = config.EMBED_MODEL
SUPPORTED_FILE = config.SUPPORTED_FILE
FOLDER_PATH = config.FOLDER_PATH
client = Client(host = "http://localhost:11434")


def chatbot(): 
    messages = [
    {"role" : "system", "content" : "You are a concise assistant."}
    ]
    while True:
        user_input = input("\n\nYou: ")
        if user_input.strip().lower() in {"exit", "quit"}:
            break
        records, chunk_vectors = index_folder(FOLDER_PATH)
        data = retrieve(user_input, chunk_vectors, records)
        context = "\n\n".join(
            [
                f"[{h["source"]} | {h["chunk_id"]}\n{h["text"]}]" for h in data
            ]

        )

        augmented_prompt = (
            f"Context: \n{context}\n\n"
            f"Question: {user_input}"
        )

        request_message = messages + [{"role": "user", "content": augmented_prompt}]
        response = client.chat(
            model="qwen3.5:4b",
            messages=request_message,
            stream=True,
            think = True,
            options = {
                "temperature" : 0.5
            }
        )
        
        reply = ""
        in_thinking = False
        print("Bot: ", end="", flush=True)
        for chunk in response:
            thinking = chunk.message.thinking
            content = chunk.message.content

            if thinking:
                if not in_thinking:
                    print("\n<think>\n", end="", flush=True)
                    in_thinking = True
                print(thinking, end="", flush=True)
            if content:
                if in_thinking:
                    print("\n</think>\n", end="", flush=True)
                    in_thinking= False
                reply += content
                print(content, end ="", flush=True)

        messages.append({"role": "user", "content" : user_input})
        messages.append({"role" : "assistant", "content" : reply})

chatbot()