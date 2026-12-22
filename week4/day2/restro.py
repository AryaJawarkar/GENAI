import os
import random
import difflib
from typing import TypedDict, Optional, Annotated, Literal
from dotenv import load_dotenv
from groq import Groq, APIError
from pydantic import BaseModel, ValidationError
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages


load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("API KEY not found")

client = Groq(api_key=api_key)
gModel = "openai/gpt-oss-20b"


# ---------------- RESTAURANT DATA ----------------

menu = {"pizza": 250, "burger": 150, "pasta": 200}
stock = {"pizza": 4, "burger": 10, "pasta": 0}

MAX_ATTEMPTS = 3        # wrong orders allowed before we stop
MAX_COOK_TRIES = 2      # first cook + 1 retry
MAX_SERVE_TRIES = 2     # first serve + 1 retry


def menu_text():
    text = ""
    for item in menu:
        text += f"- {item}: Rs {menu[item]}\n"
    return text


def chat_history(messages):
    text = ""
    for m in messages:
        if isinstance(m, HumanMessage):
            text += f"User: {m.content}\n"
        else:
            text += f"Waiter: {m.content}\n"
    return text


def find_menu_item(name):
    # fixes small spelling mistakes: "piza" -> "pizza", "burgr" -> "burger"
    if name is None:
        return None
    name = name.strip().lower()
    if name in menu:
        return name
    close = difflib.get_close_matches(name, list(menu.keys()), n=1, cutoff=0.75)
    if close:
        return close[0]
    return name


# ---------------- PYDANTIC MODEL (what LLM must return) ----------------

class OrderRequest(BaseModel):
    intent: Literal["order", "unrelated"]
    item: Optional[str] = None
    quantity: Optional[int] = None


# ---------------- STATE ----------------

class State(TypedDict):
    messages: Annotated[list, add_messages]   # full chat: user + waiter (add_messages appends, never replaces)
    intent: Optional[str]
    requested_item: Optional[str]
    requested_qty: Optional[int]
    item: Optional[str]
    quantity: Optional[int]
    price: Optional[int]
    status: str
    issue: Optional[str]
    invalid_attempts: int
    cook_retries: int
    serve_retries: int
    total: Optional[int]


# ---------------- RANDOM PROBLEMS (kept separate so tests can control them) ----------------

def kitchen_has_problem():
    return random.random() < 0.3     # 30% chance


def serving_failed():
    return random.random() < 0.2     # 20% chance


# ---------------- NODES ----------------

def ask_llm(state: State) -> State:
    # show problem from last try (menu / only N left)
    if state["issue"]:
        print(f"\nWaiter: {state['issue']}")

    user_text = input("\nYou: ")

    prompt = f"""You are a restaurant order taker. Our menu: {list(menu.keys())}.
Conversation so far:
{chat_history(state['messages'])}
User said now: {user_text}

Reply ONLY in JSON like this:
{{"intent": "order" or "unrelated", "item": "dish name in lowercase or null", "quantity": number or null}}
Any request for food or drink is intent "order", EVEN IF it is not on our menu (example: "sushi" -> item "sushi").
Use intent "unrelated" only when the message has nothing to do with food (weather, news, etc).
If the user just says yes to a previous offer, use the item and quantity from that offer.
If the user does not mention quantity, use 1.
Return only ONE dish. Quantity must be a whole number."""

    # 1. call the LLM (API can fail: rate limit, no internet, server down)
    try:
        response = client.chat.completions.create(
            model=gModel,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
    except APIError as e:
        print(f"[ask_llm] LLM service error: {e}")
        return {"messages": [HumanMessage(user_text)], "intent": "error"}

    # 2. check the reply shape (LLM can send 2 dishes, 2.5 quantity, etc.)
    try:
        order = OrderRequest.model_validate_json(response.choices[0].message.content)
    except ValidationError:
        print("[ask_llm] could not understand the reply")
        return {"messages": [HumanMessage(user_text)], "intent": "unclear"}

    print(f"[ask_llm] understood: {order}")

    return {
        "messages": [HumanMessage(user_text)],
        "intent": order.intent,
        "requested_item": order.item,
        "requested_qty": order.quantity,
    }


def take_order(state: State) -> State:
    item = find_menu_item(state["requested_item"])
    qty = state["requested_qty"]

    if qty is None:
        qty = 1

    if state["intent"] == "error":
        print("[take_order] LLM service is down")
        return {"status": "service_down", "issue": "Our ordering system is busy right now. Please try again later."}

    if state["intent"] == "unrelated":
        print("[take_order] unrelated query")
        return {"status": "unrelated"}

    if state["intent"] == "unclear" or qty < 1:
        print("[take_order] unclear order")
        issue = f"Sorry, I didn't get that. Please order one dish at a time with a whole number (like '2 pizzas').\n{menu_text()}"
        return {
            "messages": [AIMessage(issue)],
            "status": "unclear",
            "issue": issue,
            "invalid_attempts": state["invalid_attempts"] + 1,
        }

    if item not in menu or stock[item] == 0:
        print(f"[take_order] {item} not available")
        issue = f"Sorry, we don't have {item}. Here is our menu:\n{menu_text()}"
        return {
            "messages": [AIMessage(issue)],
            "status": "not_available",
            "issue": issue,
            "invalid_attempts": state["invalid_attempts"] + 1,
        }

    if qty > stock[item]:
        print(f"[take_order] only {stock[item]} {item} left")
        issue = f"We only have {stock[item]} {item}. Would you like {stock[item]}?"
        return {
            "messages": [AIMessage(issue)],
            "status": "partial",
            "issue": issue,
            "invalid_attempts": state["invalid_attempts"] + 1,
        }

    print(f"[take_order] order confirmed: {qty} {item}")
    return {
        "status": "confirmed",
        "item": item,
        "quantity": qty,
        "price": menu[item],
        "issue": None,
    }


def cook(state: State) -> State:
    print(f"[cook] cooking {state['quantity']} {state['item']}...")

    if kitchen_has_problem():
        problem = random.choice(["supplies ran short", "chef is not available"])
        print(f"[cook] problem: {problem}")
        return {
            "status": "kitchen_issue",
            "issue": f"Kitchen problem: {problem}",
            "cook_retries": state["cook_retries"] + 1,
        }

    print("[cook] dish is ready")
    return {"status": "cooked"}


def serve(state: State) -> State:
    print("[serve] serving the dish...")

    if serving_failed():
        print("[serve] oops! waiter dropped the plate")
        return {
            "status": "serve_failed",
            "issue": "The waiter dropped the plate",
            "serve_retries": state["serve_retries"] + 1,
        }

    print("[serve] dish served")
    return {"status": "served", "issue": None}


def bill(state: State) -> State:
    total = state["price"] * state["quantity"]
    print(f"[bill] {state['quantity']} x {state['item']} @ Rs {state['price']} = Rs {total}")
    return {"total": total}


def respond(state: State) -> State:
    prompt = f"""You are a polite restaurant waiter. Write a short 1-2 line message to the customer.
Order status: {state['status']}
Item: {state['item']}, Quantity: {state['quantity']}, Total bill: {state['total']}
Problem (if any): {state['issue']}
Wrong attempts: {state['invalid_attempts']} of {MAX_ATTEMPTS}

If status is unrelated, say you can only help with food orders.
If total bill is present, thank them and tell the bill amount in Rs (Indian Rupees).
Otherwise apologise, explain the problem and say the order could not be completed.
Do not promise anything else (no refunds, no new dish)."""

    try:
        response = client.chat.completions.create(
            model=gModel,
            messages=[{"role": "user", "content": prompt}],
        )
        reply = response.choices[0].message.content
    except APIError:
        # LLM is down -> simple message without LLM
        if state["total"] is not None:
            reply = f"Thank you! Your bill is Rs {state['total']}."
        elif state["status"] == "unrelated":
            reply = "Sorry, I can only help with food orders."
        else:
            reply = f"Sorry, your order could not be completed. {state['issue'] or ''}"

    print(f"\nWaiter: {reply}")
    return {"messages": [AIMessage(reply)]}


# ---------------- HELPERS (decide next node) ----------------

def route_after_order(state: State) -> str:
    if state["status"] in ("unrelated", "service_down"):
        return "respond"
    if state["status"] == "confirmed":
        return "cook"
    if state["invalid_attempts"] >= MAX_ATTEMPTS:
        return "respond"
    return "ask_llm"


def route_after_cook(state: State) -> str:
    if state["status"] == "cooked":
        return "serve"
    if state["cook_retries"] < MAX_COOK_TRIES:
        return "cook"
    return "respond"


def route_after_serve(state: State) -> str:
    if state["status"] == "served":
        return "bill"
    if state["serve_retries"] < MAX_SERVE_TRIES:
        return "cook"
    return "respond"


# ---------------- GRAPH ----------------

builder = StateGraph(State)
builder.add_node("ask_llm", ask_llm)
builder.add_node("take_order", take_order)
builder.add_node("cook", cook)
builder.add_node("serve", serve)
builder.add_node("bill", bill)
builder.add_node("respond", respond)

builder.set_entry_point("ask_llm")

builder.add_edge("ask_llm", "take_order")
builder.add_conditional_edges("take_order", route_after_order, {"ask_llm": "ask_llm", "cook": "cook", "respond": "respond"})
builder.add_conditional_edges("cook", route_after_cook, {"cook": "cook", "serve": "serve", "respond": "respond"})
builder.add_conditional_edges("serve", route_after_serve, {"cook": "cook", "bill": "bill", "respond": "respond"})
builder.add_edge("bill", "respond")
builder.add_edge("respond", END)

graph = builder.compile()


if __name__ == "__main__":
    print("Welcome! Here is our menu:")
    print(menu_text())

    start_state = {
        "messages": [AIMessage(f"Welcome! Here is our menu:\n{menu_text()}")],
        "intent": None,
        "requested_item": None,
        "requested_qty": None,
        "item": None,
        "quantity": None,
        "price": None,
        "status": "",
        "issue": None,
        "invalid_attempts": 0,
        "cook_retries": 0,
        "serve_retries": 0,
        "total": None,
    }

    final = graph.invoke(start_state)

    print("\n---------------- CHAT HISTORY (from state) ----------------")
    print(chat_history(final["messages"]))
