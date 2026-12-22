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

# prompt = "I love you"

max_tokens = 100

message_system ={
    "role": "system",
    "content": "you are my loving girlfriend"
}

# message = {
#     "role": role,
#     "content": prompt
# }

prompt1 = "Hii"

prompt2 = "Explain time travel in detail"

prompt3 = "Write 1000 words essay on ML"

prompts = [prompt1, prompt2]

for prompt in prompts:
    message = {
        "role": role,
        "content": prompt
    }
    messages=[message]
    response = client.chat.completions.create(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
    usage = response.usage
    print(f"Prompt: {prompt}  --> input tokens: {usage.prompt_tokens}, completion_tokens: {usage.completion_tokens}, total_tokens: {usage.total_tokens} Finish reason: {response.choices[0].finish_reason}")
    # print(response.choices[0].message.content);


# messages= [message_system,message]

# response = client.chat.completions.create(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)

# print(response.choices[0].message.content);