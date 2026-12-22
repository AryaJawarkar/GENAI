import os
from dotenv import load_dotenv
from pathlib import Path
from groq import Groq
import numpy as np
from sentence_transformers import SentenceTransformer

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b));

model = SentenceTransformer("all-MiniLM-L6-v2");

text = "my name is arya"

t1="There are 24 paid leaves"
t2="cat is a wild animal"


# embedding=model.encode(text)
# print(embedding.shape)
# print(embedding[:10])


v1 = model.encode(t1);
v2 = model.encode(t2);

similarity = cosine_similarity(v1, v2);
print(similarity);