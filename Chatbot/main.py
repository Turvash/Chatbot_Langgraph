from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from typing import TypedDict, Annotated
from pydantic import BaseModel, Field
from langgraph.graph import add_messages
from dotenv import load_dotenv


load_dotenv()
checkpointer = MemorySaver()


llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V3.2",
    task="conversational"
)

model = ChatHuggingFace(llm=llm)

class ChatState(TypedDict):
    messages : Annotated[list[BaseMessage], add_messages]

def chat_node(state:ChatState):
    messages = state["messages"]
    response = model.invoke(messages)
    return {"messages":[response]}

graph = StateGraph(ChatState)

graph.add_node("chat_node",chat_node)

graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)

initial_state = {
    'messages': [HumanMessage(content='What is the capital of india')]
}
"""
response = chatbot.invoke(initial_state)['messages'][-1].content
print(response)
"""

if __name__ == "__main__":
    while True:
        thred_id = "1"
        user_message = input("Type here: ")
        print("User:", user_message)
        if user_message.strip().lower() in ["exit", "bye","end"]:
            break
        config = {"configurable":{"thread_id":thred_id}}
        response = chatbot.invoke({"messages":[HumanMessage(content=user_message)]}, config=config)
        print( "AI: ", response["messages"][-1].content)
