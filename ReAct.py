from typing import Annotated, Sequence, TypedDict
from langchain_core.messages import SystemMessage, BaseMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
import os

from langgraph.prebuilt import ToolNode

# ---------- LOAD ENV ----------
load_dotenv()

# ---------- STATE ----------
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

# ---------- TOOL ----------
@tool
def add(a: int, b: int):
    """Add two numbers and return the result."""
    return a + b
@tool
def subtract(a: int, b: int):
    """Subtract two numbers and return the result."""
    return a - b

@tool
def multiply(a: int, b: int):
    """Multiply two numbers and return the result."""
    return a * b

tools = [add, subtract, multiply]

# ---------- MODEL (GitHub Models) ----------
model = ChatOpenAI(
    api_key=os.getenv("GITHUB_API_KEY"),
    base_url="https://models.inference.ai.azure.com",
    model="gpt-4o-mini",
    temperature=0
).bind_tools(tools)

# ---------- MODEL NODE ----------
def model_call(state: AgentState) -> AgentState:
    system_prompt = SystemMessage(content="You are a helpful assistant.")

    response = model.invoke(
        [system_prompt] + state["messages"]
    )

    return {"messages": [response]}

# ---------- CONDITION ----------
def should_continue(state: AgentState):
    last_message = state["messages"][-1]

    if not last_message.tool_calls:
        return "end"
    else:
        return "continue"

# ---------- GRAPH ----------
graph = StateGraph(AgentState)

graph.add_node("our_agent", model_call)

tool_node = ToolNode(tools=tools)
graph.add_node("tools", tool_node)

graph.set_entry_point("our_agent")

graph.add_conditional_edges(
    "our_agent",
    should_continue,
    {
        "continue": "tools",
        "end": END
    },
)

graph.add_edge("tools", "our_agent")

app = graph.compile()

# ---------- OUTPUT ----------
def print_stream(stream):
    for s in stream:
        message = s["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()

# ---------- RUN ----------
inputs = {"messages": [("user", "Add 3 + 4, add 5 + 6")]}

print_stream(app.stream(inputs, stream_mode="values"))