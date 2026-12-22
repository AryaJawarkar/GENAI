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

from pydantic import BaseModel

class Ticket(BaseModel):
    name: str
    order_no: str
    issue: str
    email: str

schema = Ticket.model_json_schema();

response_format = {
    "type": "json_object"
}

text = "Hi, I'm Pratyush Deshmukh. The iPhone 15 I bought from your store (Order #ORD-48213) keeps overheating and the screen flickers. I want a replacement or refund. You can reach me at pratyush.deshmukh@example.com or +91 98765 43210, Flat 204, Shivaji Residency, Nagpur."

prompt = f"""
This is a customer ticket please extract personla info provit it to me.{text}
"""

sys_prompt =  f"""
Extract the info of the person strictly based on this schema and give me in JSON format. {schema}
"""

sys_message = {
    "role": "system",
    "content": sys_prompt
}

message = {
    "role": role,
    "content": prompt
}


messages= [sys_message, message]

response = client.chat.completions.create(model=model, messages=messages, response_format=response_format)
answer = response.choices[0].message.content
print(answer);

import json 

raw_json = answer;
data_file = json.loads(raw_json)

ticket = Ticket(**data_file)

print(ticket.name)
print(ticket.order_no)
print(ticket.issue)
print(ticket.email)