from typing import TypedDict
from langgraph.graph import END, StateGraph

class State(TypedDict):
    number: int

def double_number(state: State) -> State:
    print(f"Doubling {state['number']} to {state['number'] * 2}")
    return {"number": state["number"] * 2}

def finish(state: State) -> State:
    print(f"Finishing with {state['number']}")
    return {"number": state["number"]}

def helper(state: State) -> str:
    if state["number"] < 100:
        return "double"
    else:
        return "finish"

builder = StateGraph(State)
builder.add_node("double", double_number)
builder.add_node("finish", finish)


builder.set_entry_point("double")

builder.add_conditional_edges("double", helper, {"double": "double", "finish": "finish"})

builder.add_edge("finish", END)

graph = builder.compile()

if __name__ == "__main__":
    graph.invoke({"number": 1})