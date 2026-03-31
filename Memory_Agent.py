from typing import TypedDict, List, Union
from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import AzureChatOpenAI   # ✅ changed
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
import os

# ---------- LOAD ENV ----------
load_dotenv()


# ---------- STATE ----------
class AgentState(TypedDict):
    messages: List[Union[HumanMessage, AIMessage]]


# ---------- LLM (ONLY THIS PART CHANGED) ----------
llm = ChatOpenAI(
    api_key=os.getenv("GITHUB_API_KEY"),
    base_url="https://models.inference.ai.azure.com",
    model="gpt-4o-mini"
)

# ---------- NODE (SAME) ----------
def process(state: AgentState) -> AgentState:
    """This node sends messages to LLM and gets response"""

    response = llm.invoke(state["messages"])

    state["messages"].append(
        AIMessage(content=response.content)
    )

    print(f"\nAI: {response.content}")
    print("CURRENT STATE: ", state["messages"])

    return state


# ---------- GRAPH (SAME) ----------
graph = StateGraph(AgentState)

graph.add_node("process", process)

graph.add_edge(START, "process")
graph.add_edge("process", END)

agent = graph.compile()


# ---------- CHAT LOOP (SAME) ----------
conversation_history = []

print("Chatbot started! Type 'exit' to stop.\n")

user_input = input("Enter: ")

while user_input != "exit":
    conversation_history.append(HumanMessage(content=user_input))
    result = agent.invoke({"messages": conversation_history})
    conversation_history = result["messages"]
    user_input = input("Enter: ")


with open("logging.txt", "w") as file:
    file.write("Your Conversation Log:\n")
    
    for message in conversation_history:
        if isinstance(message, HumanMessage):
            file.write(f"You: {message.content}\n")
        elif isinstance(message, AIMessage):
            file.write(f"AI: {message.content}\n\n")
    
    file.write("End of Conversation")

print("Conversation saved to logging.txt")