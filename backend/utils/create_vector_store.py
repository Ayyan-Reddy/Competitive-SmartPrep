# backend/rag/create_vector_store.py

from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from load_documents import load_and_split_documents
import os


def create_faiss_index(pdf_path, index_path):
    docs = load_and_split_documents(pdf_path)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    db = FAISS.from_documents(docs, embeddings)
    db.save_local(index_path)
    print(f"✅ Vector DB created and saved to {index_path}")
