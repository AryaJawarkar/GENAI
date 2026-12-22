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

prompt = "Do you know Carryminati? If yes, then tell me about Elvish Yadav."

message = {
    "role": role,
    "content": prompt
}


messages= [message]

stream = client.chat.completions.create(model=model, messages=messages, reasoning_effort="low", stream=True)

# print(response.choices[0].message.content);
for chunk in stream:
    content = chunk.choices[0].delta.content;
    if content:
        print(content, end="", flush=True)