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


JD = """We are hiring a Backend Python Developer.

Requirements:
- Strong Python
- FastAPI or Django
- PostgreSQL
- Docker
- AWS
- REST APIs
- 2+ years of experience
"""


RESUME="""
Name: Rahul Sharma

Experience:
3 years as a Software Developer.

Skills:
Python, FastAPI, MySQL, Docker,
REST APIs, Git

Projects:
Built a food delivery backend using
FastAPI and MySQL.

Deployed applications using Docker.
"""


def ask_llm(sysprompt, usrprompt):
    messages = [
        {"role": "system", "content": sysprompt},
        {"role": "user", "content": usrprompt}
    ]
    response = client.chat.completions.create(model=model, messages=messages)
    return response.choices[0].message.content

def resume_extractor():
    sys_prompt = """
    You are a professional HR assistant. Extract the skills from the candidates resume provided.
    Only return the skills no other information. Do not invent any skillsby yourself.
    Output Format:
    Skills should be separated by commas. Just return comma separated skills do not return any other filler information
    """
    usr_prompt = f"Extract skills from the following resume:\n{RESUME}"

    return ask_llm(sys_prompt, usr_prompt)


def JD_extractor():
    sys_prompt = """
    You are a professional HR assistant. Extract the skills from the Job description  provided.
    Only return the skills no other information. Do not invent any skills by yourself.
    Output Format:
    Skills should be separated by commas. Just return comma separated skills do not return any other filler information
    """
    usr_prompt = f"Extract skills from the JD:\n{JD}"

    return ask_llm(sys_prompt, usr_prompt)

def find_match_and_score(resume_skills, jd_skills):
    system_prompt="""
    You are a professional HR assistant. compare the skills of candidate and the skills required in the JD and produce a final score between
    1 and 100. also produce a short verdict whther the candidate is a good fit for the role.
    """
    user_prompt=f"""
    Compare and match the skills
    JD:
    {jd_skills}
    Candidate:
    {resume_skills}
    """
    return ask_llm(system_prompt, user_prompt)


resume_skills = resume_extractor()
print("Resume Skills:", resume_skills)
jd_skills = JD_extractor();
print("JD Skills:", jd_skills)
answer = find_match_and_score(resume_skills, jd_skills)
print("Final Score and Verdict:", answer)