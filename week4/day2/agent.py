import os
from dotenv import load_dotenv
from groq import Groq
from tavily import TavilyClient
import json
import math
from datetime import date


load_dotenv();
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("API KEY not found")

tavily_api_key = os.getenv("TAVILY_API_KEY")

if not tavily_api_key:
    raise ValueError("TAVILY API KEY not found")

client = Groq(api_key=api_key)
tavily_client = TavilyClient(api_key=tavily_api_key)

gModel = "openai/gpt-oss-20b"

print("Groq connected successfully")


# ---------------- TAVILY CREDIT LIMITS ----------------
# basic search = 1 Tavily credit, so we keep searches limited

MAX_SEARCHES_PER_QUESTION = 2   # max web searches for one user question
MAX_SEARCHES_PER_SESSION = 20   # max web searches until you exit the program
MAX_RESULTS = 3                 # results per search (does not change credit cost, keeps prompt small)

search_count = 0                # total searches done in this session
search_cache = {}               # same query again -> reuse old result, no credit used


# ---------------- TOOL FUNCTIONS ----------------

def calculator(expression):
    print(f"[calculator] expression: {expression}")

    # only allow numbers, operators, brackets and math function names
    allowed_chars = "0123456789+-*/%.() ,abcdefghijklmnopqrstuvwxyz_"
    for ch in expression.lower():
        if ch not in allowed_chars:
            return f"Error: invalid character '{ch}' in expression"

    allowed_names = {
        "sqrt": math.sqrt,
        "pow": math.pow,
        "abs": abs,
        "round": round,
        "log": math.log,
        "log10": math.log10,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "pi": math.pi,
        "e": math.e,
    }

    try:
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return str(result)
    except Exception as err:
        return f"Error: could not calculate '{expression}' -> {err}"


def web_search(query):
    global search_count
    print(f"[web_search] query: {query}")

    # same query already searched -> return cached result (0 credits)
    cache_key = query.strip().lower()
    if cache_key in search_cache:
        print("[web_search] using cached result, no credit used")
        return search_cache[cache_key]

    if search_count >= MAX_SEARCHES_PER_SESSION:
        return "Error: web search limit for this session reached. Answer with what you already know and tell the user."

    try:
        response = tavily_client.search(
            query=query,
            search_depth="basic",     # basic = 1 credit, advanced = 2 credits
            max_results=MAX_RESULTS
        )
    except Exception as err:
        return f"Error: web search failed -> {err}"

    search_count += 1
    print(f"[web_search] Tavily searches used this session: {search_count}/{MAX_SEARCHES_PER_SESSION}")

    results = response.get("results", [])

    if not results:
        return "No results found."

    output = []
    for i, result in enumerate(results):
        output.append(f"{i+1}. {result['title']}\n{result['content']}\nSource: {result['url']}")

    final_output = "\n\n".join(output)
    search_cache[cache_key] = final_output

    return final_output


# map tool name -> python function
available_functions = {
    "calculator": calculator,
    "web_search": web_search,
}


# ---------------- TOOL DEFINITIONS (sent to the LLM) ----------------

available_tools = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "Evaluates a math expression and returns the exact result. "
                "Use this for ANY arithmetic or numeric calculation: addition, subtraction, "
                "multiplication, division, percentages, powers, square roots, averages, etc. "
                "Do NOT use this for looking up facts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": (
                            "A valid Python-style math expression. "
                            "Use * for multiply, / for divide, ** for power, "
                            "sqrt(x) for square root. Example: '(25 * 4) + sqrt(81)' "
                            "or '2400 * 15 / 100' for 15% of 2400."
                        )
                    }
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Searches the internet and returns the top results (title, snippet, link). "
                "Use this for current events, news, latest information, live data like prices "
                "or weather, facts about people/places/companies, or anything you are not sure about. "
                "Do NOT use this for pure math."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A short, clear search query. Example: 'current CEO of Microsoft'"
                    }
                },
                "required": ["query"]
            }
        }
    }
]


# ---------------- SYSTEM PROMPT ----------------

SYSTEM_PROMPT = f"""
You are a helpful AI assistant that can use tools to answer the user's question accurately.

Today's date is {date.today()}. Your own knowledge may be outdated, so for anything
"latest", "current" or "recent", do NOT guess the year from memory - search with words
like "latest" or use today's year.

You have access to 2 tools:

1. calculator
   - Use it for ANY math: arithmetic, percentages, powers, square roots, averages, unit math.
   - Never calculate numbers in your head, always call the calculator, even for simple sums.
   - Pass a clean math expression, for example "1250 * 18 / 100".

2. web_search
   - Use it when the question needs real-world or up-to-date information:
     news, current events, prices, weather, sports scores, people, companies, recent releases,
     or any fact you are not 100% sure about.
   - Write a short, focused search query using the user's own words.
   - Web search is limited, so search at most ONCE per fact. Do not repeat similar searches.
   - Never add a year to the query unless the user wrote one.
     Example: "latest FIFA World Cup winner", NOT "2022 FIFA World Cup winner".

How to decide:
- Only math in the question -> use calculator.
- Needs facts or latest info -> use web_search.
- Needs facts AND math (example: "What is Tesla's stock price times 10?")
  -> first call web_search to get the number, then call calculator with that number.
- Greetings, general chit-chat, or simple general knowledge that does not change over time
  (example: "What is an API?") -> answer directly, no tool needed.

Rules:
- Never make up facts or numbers. If a tool returns an error or no results, say so honestly.
- After you get tool results, give the user a clear, short final answer.
- When you used web_search, mention the source link(s) at the end.
"""


# ---------------- AGENT LOOP ----------------

def run_agent(user_query, max_steps=5):
    searches_this_question = 0
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": user_query
        }
    ]

    for step in range(max_steps):
        response = client.chat.completions.create(
            model=gModel,
            messages=messages,
            tools=available_tools,
            tool_choice="auto"
        )

        response_message = response.choices[0].message
        tool_calls = response_message.tool_calls

        # no tool needed -> this is the final answer
        if not tool_calls:
            return response_message.content

        # add assistant's tool call request to history
        messages.append({
            "role": "assistant",
            "content": response_message.content,
            "tool_calls": [
                {
                    "id": tool_call.id,
                    "type": "function",
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments
                    }
                }
                for tool_call in tool_calls
            ]
        })

        # run every tool the LLM asked for
        for tool_call in tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)

            print(f"\nStep {step+1} -> LLM chose tool: {function_name} with args: {function_args}")

            function_to_call = available_functions.get(function_name)

            if function_name == "web_search" and searches_this_question >= MAX_SEARCHES_PER_QUESTION:
                tool_result = "Error: web search limit for this question reached. Answer using the results you already have."
            elif function_to_call:
                if function_name == "web_search":
                    searches_this_question += 1
                tool_result = function_to_call(**function_args)
            else:
                tool_result = f"Error: tool '{function_name}' not found"

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": function_name,
                "content": tool_result
            })

    return "Sorry, I could not finish the answer within the step limit."


# ---------------- ASK YOUR OWN QUESTIONS ----------------

print("\nAgent ready! Type your question (type 'exit' to quit)")

while True:
    question = input("\nYou: ").strip()

    if question.lower() in ["exit", "quit"]:
        print(f"Bye! Tavily searches used this session: {search_count}")
        break

    if not question:
        continue

    answer = run_agent(question)
    print("\nAgent:")
    print(answer)
