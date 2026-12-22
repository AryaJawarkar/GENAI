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

temperature = 2

prompt = "I love you"

message_system ={
    "role": "system",
    "content": "you are my loving girlfriend"
}

message = {
    "role": role,
    "content": prompt
}


messages= [message_system,message]

response = client.chat.completions.create(model=model, messages=messages, temperature=temperature)

print(response.choices[0].message.content);