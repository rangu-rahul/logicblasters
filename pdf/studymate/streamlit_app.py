# streamlit_app.py

import streamlit as st
import numpy as np

from app.pdf_handler import extract_text_from_pdf, chunk_text
from app.retriever import embed_chunks, build_faiss_index, get_top_k_chunks
from app.llm_client import generate_answer

st.set_page_config(page_title="📚 StudyMate - HuggingFace Q&A")
st.title("📘 StudyMate: Ask Questions from PDFs (TinyLlama Version)")

uploaded_files = st.file_uploader("Upload PDF files", type="pdf", accept_multiple_files=True)

if uploaded_files:
    all_chunks = []

    for file in uploaded_files:
        st.info(f"Processing file: {file.name}")
        text = extract_text_from_pdf(file)

        if not text.strip():
            st.warning(f"⚠️ No readable text found in {file.name}. It might be a scanned or image-based PDF.")
            continue

        chunks = chunk_text(text)
        all_chunks.extend(chunks)

    st.success("✅ PDFs processed successfully!")
    st.markdown(f"**Total chunks extracted:** `{len(all_chunks)}`")

    if not all_chunks:
        st.error("❌ No text chunks extracted. Please upload readable PDF files.")
    else:
        # Generate embeddings
        embeddings = embed_chunks(all_chunks)

        if len(embeddings) == 0:
            st.error("❌ Failed to generate embeddings. Check if the text is meaningful.")
        else:
            # Build FAISS index
            index = build_faiss_index(np.array(embeddings))

            # Input question
            st.markdown("## 🧠 Ask a Question")
            question = st.text_input("Ask a question from your study material:")

            if question:
                top_chunks = get_top_k_chunks(question, all_chunks, embeddings, index)
                answer = generate_answer(question, top_chunks)

                st.markdown("### ✅ Answer")
                st.write(answer)

                with st.expander("📌 Reference Context"):
                    for i, chunk in enumerate(top_chunks):
                        
                        st.markdown(f"**Chunk {i+1}:**\n{chunk}")
