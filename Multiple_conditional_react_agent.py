from typing import Annotated, Sequence, TypedDict
from dotenv import load_dotenv
import os

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

# ---------- LOAD ENV ----------
load_dotenv()

# ---------- STATE ----------
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]

# ---------- TOOLS ----------
@tool
def add(a: int, b: int):
    """Add two numbers"""
    return a + b

tools = [add]

# ---------- MODEL ----------
model = ChatOpenAI(
    api_key=os.getenv("GITHUB_API_KEY"),
    base_url="https://models.inference.ai.azure.com",
    model="gpt-4o-mini",
    temperature=0
).bind_tools(tools)

# ---------- AGENT NODE ----------
def model_call(state: AgentState):
    system_prompt = SystemMessage(content="You are a helpful AI assistant.")

    response = model.invoke(
        [system_prompt] + state["messages"]
    )

    return {"messages": [response]}

# ---------- EXTRA NODE (JOKE HANDLER) ----------
def joke_node(state: AgentState):
    return {
        "messages": [
            SystemMessage(content="😂 Here’s a joke: Why did the AI go broke? Because it used up all its cache!")
        ]
    }

# ---------- CONDITION ----------
def should_continue(state: AgentState):
    last_message = state["messages"][-1]

    # Tool call → go to tools
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"

    # If user asked joke → go to joke node
    user_text = str(state["messages"][0].content).lower()
    if "joke" in user_text:
        return "joke"

    # Otherwise end
    return "end"

# ---------- GRAPH ----------
graph = StateGraph(AgentState)

graph.add_node("agent", model_call)
graph.add_node("tools", ToolNode(tools))
graph.add_node("joke", joke_node)

graph.set_entry_point("agent")

# 🔥 MULTIPLE EDGES
graph.add_conditional_edges(
    "agent",
    should_continue,
    {
        "tools": "tools",
        "joke": "joke",
        "end": END,
    },
)

graph.add_edge("tools", "agent")

app = graph.compile()

# ---------- RUN ----------
inputs = {
    "messages": [
        ("user", "Add 5 + 3 and also tell me a joke")
    ]
}

for s in app.stream(inputs, stream_mode="values"):
    msg = s["messages"][-1]
    msg.pretty_print()