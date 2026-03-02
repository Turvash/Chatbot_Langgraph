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


class BlogState(TypedDict):
    topic: str
    outline: str
    blog_post: str

def create_outline(state: BlogState) -> BlogState:
    title = state["topic"]
    prompt = f"Create a detailed outline for a blog post about {title}."
    outline = model.invoke(prompt).content
    state["outline"] = outline
    return state

def create_blog(state: BlogState) -> BlogState:
    title = state["topic"]
    outline = state["outline"]
    prompt = f"Write a blog post about {title} based on the following outline: {outline}"
    blog_post = model.invoke(prompt).content
    state["blog_post"] = blog_post
    return state


graph = StateGraph(BlogState)
graph.add_node("create_outline",create_outline)
graph.add_node("create_blog",create_blog)

graph.add_edge(START, "create_outline")
graph.add_edge("create_outline", "create_blog")
graph.add_edge("create_blog", END)

workflow = graph.compile()
initial_state = {"topic": "The Benefits of Meditation"}
final_state = workflow.invoke(initial_state)
print(final_state["blog_post"])