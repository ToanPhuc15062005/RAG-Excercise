from chatbot import text_to_chunk, embed_chunk, index_folder

file_name = "docs/test.md"

with open(file_name, "r", encoding="utf-8") as f:
    raw_text = f.read()
chunks = text_to_chunk(raw_text, chunk_size=500, overlap=100)
vectors = embed_chunk(chunks)
print(chunks)
print(vectors)

records, vectors = index_folder("docs/")

print(records)
