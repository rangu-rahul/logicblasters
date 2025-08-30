from transformers import pipeline

qa_pipeline = pipeline("text-generation", model="TinyLlama/TinyLlama-1.1B-Chat-v1.0")

def generate_answer(question, top_chunks):
    prompt = f"""You are an assistant. Use the context below to answer the question.

Context:
{chr(10).join(top_chunks)}

Question: {question}
Answer:"""
    
    response = qa_pipeline(prompt, max_new_tokens=200)[0]['generated_text']
    return response.split("Answer:")[-1].strip()
