import os
from dotenv import load_dotenv
from pathlib import Path
from groq import Groq
import numpy as np
from sentence_transformers import SentenceTransformer

load_dotenv();
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("API KEY not fuond")

client = Groq(api_key=api_key)


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b));

model = SentenceTransformer("all-MiniLM-L6-v2");
gModel = "openai/gpt-oss-20b"

documents = [
    "Employees receive 24 days of paid leave per year.",
   
    "Employees work from the office on Tuesday, Wednesday and Thursday. "
    "Monday and Friday are optional work-from-home days.",
   
    "Employees receive Rs 3000 per month for gym reimbursement.",
   
    "Employees can claim Rs 2000 per month for home internet.",
   
    "Employees have a 90 day notice period."
]


doc_embeddings = model.encode(documents);

def get_most_rel_doc(q_embedding):
    similarities = [cosine_similarity(q_embedding, doc_embedding) for doc_embedding in doc_embeddings]
    most_rel_doc_index = np.argmax(similarities)
    return documents[most_rel_doc_index]


def ask_llm(query, context):
    sys_prompt=f"""answer in one line only. Answer only based on this context. do not hallucinate. Context: {context}"""
    sysmessage = {
        "role": "system",
        "content": sys_prompt
    }
    message = {
        "role": "user",
        "content": query
    }
    messages = [sysmessage, message]
    response = client.chat.completions.create(model=gModel, messages=messages)
    return response.choices[0].message.content


query = "How much vacation do I get?"
q_embedding = model.encode(query);

context = get_most_rel_doc(q_embedding);
answer = ask_llm(query, context);

print(answer)