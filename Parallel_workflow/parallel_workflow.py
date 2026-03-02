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

class BatsmanState(TypedDict):
    runs:int
    balls:int
    fours:int
    sixes:int
    
    sr:float
    bpb:float
    boundry_percentage:float
    summary:str

def calculate_sr(state: BatsmanState) -> BatsmanState:
    runs = state["runs"]
    balls = state["ballt"]
    sr = (runs/balls)*100
    state["sr"] = sr
    return state["sr"]

def calculate_bpb(state: BatsmanState) -> BatsmanState:
    runs = state["runs"]
    balls = state["balls"]
    bpb = balls/runs if runs > 0 else 0
    state["bpb"] = bpb
    return state['bpb']

def calculate_boundry_percentage(state: BatsmanState) -> BatsmanState:
    fours = state["fours"]
    sixes = state["sixes"]
    balls = state["balls"]
    total_boundries = fours + sixes
    boundry_percentage = (total_boundries/balls)*100 if balls > 0 else 0
    state["boundry_percentage"] = boundry_percentage
    return state['boundry_percentage']

def summary(state: BatsmanState) -> BatsmanState:
    summary = f"Runs: {state['runs']}, Balls: {state['balls']}, Fours: {state['fours']}, Sixes: {state['sixes']}, Strike Rate: {state['sr']:.2f}, Balls per Run: {state['bpb']:.2f}, Boundry Percentage: {state['boundry_percentage']:.2f}%"
    state["summary"] = summary
    return state['summary']

graph = StateGraph(BatsmanState)

graph.add_node("calculate_sr", calculate_sr)
graph.add_node("calculate_bpb", calculate_bpb)
graph.add_node("calculate_boundry_percentage", calculate_boundry_percentage)
graph.add_node("summary", summary)

graph.add_edge(START, "calculate_sr")
graph.add_edge(START, "calculate_bpb")
graph.add_edge(START, "calculate_boundry_percentage")
graph.add_edge("calculate_sr", "summary")
graph.add_edge("calculate_bpb", "summary")
graph.add_edge("calculate_boundry_percentage", "summary")

graph.add_edge("summary", END)

workflow = graph.compile()

initial_state = {"runs": 80, "balls": 60, "fours": 8, "sixes": 2}
print(workflow.invoke(initial_state))