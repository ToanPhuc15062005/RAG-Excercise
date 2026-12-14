from ollama import Client
from pathlib import Path
import numpy as np

import src.config
EMBED_MODEL = src.config.EMBED_MODEL
FOLDER_PATH = src.config.FOLDER_PATH
SUPPORTED_FILE = src.config.SUPPORTED_FILE
client = Client(host="http://localhost:11434")

def text_to_chunk(text: str, chunk_size: int = 500, overlap:int = 100):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap
    return chunks

def embed_chunk(chunks: list[str], batch_size = 32) -> np.ndarray:
    all_vectors  = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+ batch_size]
        response = client.embed(model=EMBED_MODEL, input=batch)
        all_vectors.append(np.array(response.embeddings, dtype=np.float32))
    
    vectors = np.vstack(all_vectors)
    normalize = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(normalize, 1e-12, None)

def file_to_vector(file_name:str):
    with open(file_name, "r", encoding="utf-8") as f:
        raw_text = f.read()
    chunks = text_to_chunk(raw_text, chunk_size=500, overlap=100)
    chunk_vector = embed_chunk(chunks)
    return chunk_vector

def index_folder(folder_path: str):
    root = Path(folder_path)
    records = []
    for file_path in sorted(root.rglob("*")):
        if (
            not file_path.is_file() or 
            file_path.suffix.lower() not in SUPPORTED_FILE
        ):
            continue
        raw_text = file_path.read_text(encoding="utf-8", errors="ignore")
        file_chunks = text_to_chunk(raw_text, chunk_size=500, overlap=100)

        for idx, chunk in enumerate(file_chunks):
            records.append({
                "source": str(file_path.relative_to(root)),
                "chunk_id": idx,
                "text": chunk
            })
    if not records:
        raise ValueError(f"No readable files found in {folder_path}")
    vectors = embed_chunk([r["text"] for r in records])
    return records, vectors

def retrieve(query: str, chunk_vectors: np.array, records: list[dict], top_k: int=3, min_score: float=0.0, ) -> list[str]:
    query_vector = embed_chunk([query])[0]
    scores = chunk_vectors @ query_vector
    top_indices = np.argsort(scores)[::-1][:top_k]
    results = []

    for i in top_indices:
        score = float(scores[i])
        if score >= min_score:
            results.append({**records[i], "score" : score})
    return results