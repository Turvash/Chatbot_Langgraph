from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = "deepseek-ai/DeepSeek-V3.2",
    task= "text-generation"
)

model = ChatHuggingFace(llm = llm)

class LLMstate(TypedDict):
    question: str
    answer: str

def LLM_QA(state: LLMstate) -> LLMstate:
    question = state["question"]
    response = model.invoke(question).content
    state["answer"] = response
    return state

graph = StateGraph(LLMstate)

graph.add_node("LLM_QA",LLM_QA)

graph.add_edge(START, "LLM_QA")
graph.add_edge("LLM_QA", END)

workflow = graph.compile()

initial_state = {"question": "What is the capital of France?"}

final_state = workflow.invoke(initial_state)

print(final_state["answer"])