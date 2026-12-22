import os
from dotenv import load_dotenv
from pathlib import Path
from groq import Groq
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct, Filter, FieldCondition, MatchValue, MatchAny, PayloadSchemaType
from sentence_transformers import SentenceTransformer
import json


load_dotenv();
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("API KEY not fuond")

client = Groq(api_key=api_key)
qclient = QdrantClient(path="./qdrant_data")
# qclient = QdrantClient(url="http://localhost:6333")

print("Qdrant connected successfully")

COLLECTION_NAME = "knowledge_filter"
EMBEDDING_SIZE = 384

# Delete collection if it already exists
if qclient.collection_exists(COLLECTION_NAME):
    print(f"Deleting existing collection: {COLLECTION_NAME}")
    qclient.delete_collection(COLLECTION_NAME)


# Create collection
qclient.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(
        size=EMBEDDING_SIZE,
        distance=Distance.COSINE,
    ),
)

print(f"Created collection: {COLLECTION_NAME}")
print(f"Vector size: {EMBEDDING_SIZE}")
print("Distance: COSINE")

qclient.create_payload_index(
    collection_name=COLLECTION_NAME,
    field_name="category",
    field_schema=PayloadSchemaType.KEYWORD
)


with open("knowledge.json", "r", encoding="utf-8") as f:
    documents = json.load(f)

print(f"Loaded {len(documents)} documents")


# def cosine_similarity(a, b):
#     return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b));

print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2");

print("Embedding model ready!")
texts = [document["text"] for document in documents]

embeddings = model.encode(texts);

print(f"Generated {len(embeddings)} embeddings")
print(f"Embedding size: {len(embeddings[0])}")

gModel = "openai/gpt-oss-20b"


# creating qdrant points

points = [];

for i, embedding in enumerate(embeddings):
    point = PointStruct(
        id=i+1,
        vector=embedding.tolist(),
        payload=documents[i]
    )
    points.append(point)

# upload to qdrant
qclient.upsert(
    collection_name = COLLECTION_NAME,
    points = points
)


def search(query, top_k=3):
    qembedding = model.encode(query).tolist();
    results = qclient.query_points(
        collection_name=COLLECTION_NAME,
        query=qembedding,
        limit=top_k,
        with_payload=True
    ).points
    return results;


def search(query, top_k=3, query_filter=None):
    qembedding = model.encode(query).tolist();
    results = qclient.query_points(
        collection_name=COLLECTION_NAME,
        query=qembedding,
        limit=top_k,
        with_payload=True,
        query_filter=query_filter
    ).points
    return results;


reimbursement_filter = Filter(
    must=[
        FieldCondition(
            key="category",
            match=MatchValue(value="reimbursement")
        )
    ]
)


query = "How many vacation do i get?"

results = search(query, top_k=3, query_filter=reimbursement_filter);

print("\nSearch results:")

for result in results:
    print(f"Score: {result.score:.3f}")
    print(result.payload["text"])
    print()

def ask_llm(quest, context):
    prompt = f"""
    Answer the question using only the information provided below.

    Context:
    {context}

    Question:
    {quest}

    If the answer is not present in the context, say:
    "I don't know based on the provided information."
    """

    response = client.chat.completions.create(
        model=gModel,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content


question = "How many vacation do i get?"

results = search(question, top_k=3)

context = "\n".join([result.payload["text"] for result in results])

answer = ask_llm(question, context);

print("\nFinal Answer:")
print(answer)

qclient.close()