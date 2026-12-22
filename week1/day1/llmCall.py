import os
from dotenv import load_dotenv
from pathlib import Path
from groq import Groq

load_dotenv();

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("API KEY not fuond")

client = Groq(api_key=api_key)

model = "openai/gpt-oss-20b"

role = "user"

prompt = "Do you know Carryminati?"

message = {
    "role": role,
    "content": prompt
}


messages= [message]

response = client.chat.completions.create(model=model, messages=messages)

print(response.choices[0].message.content);