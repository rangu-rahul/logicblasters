# Embedding + FAISS Search
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')  # Lightweight embedder

def embed_chunks(chunks):
    return model.encode(chunks)

def build_faiss_index(embeddings):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index

def get_top_k_chunks(query, chunks, embeddings, index, k=3):
    query_vector = model.encode([query])
    D, I = index.search(query_vector, k)
    return [chunks[i] for i in I[0]]
