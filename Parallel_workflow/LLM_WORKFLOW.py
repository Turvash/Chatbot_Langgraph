"""
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import operator

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id = "deepseek-ai/DeepSeek-V3.2",
    task= "text-generation"
)

model = ChatHuggingFace(llm = llm)

class EvaluationSchema(BaseModel):
    feedback:str = Field(description="Detailed Feedback for the essay")
    score:int = Field(description = "Score out of 10",ge=0,le=10)

structured_model = model.with_structured_output(EvaluationSchema)

essay = Laptop computers come in a variety of configurations. Most normal components of a laptop, must be manufactured differently than their desktop equivalents due to the components needing to be smaller and able to perform the same functions with less space and power. Because of this, laptop computers are normally more expensive than equivalently desktop systems due to the higher expense of manufacturing.

Laptops are convenient but also have disadvantages compared to desktops. Laptop computers are difficult to repair, upgrade or modify. While storage drives and RAM are usually accessible because these are the things you will most likely upgrade, it is often difficult to modify or replace your CPU, graphics chip or motherboard. These jobs will usually require professional technician.

Additionally, while in a desktop computer the possible configurations are almost unlimited, laptop configurations are very limited to those provided by laptop manufacturers. 

Laptops have lower space requirements than desktops. Because a laptop is a complete computer, you aren’t dependent on peripherals like mouse, keyboard and monitor, although you can easily add these things and even plug your laptop into a larger monitor or TV. They are far more portable than desktop PCs, perfect for students and mobile professionals if they need to access email or Internet while away from their home.


prompt = f"Evaluate the following essay and provide detailed feedback and a score out of 10:\n\n{essay}"
structured_model.invoke(prompt)

class UPCSState(TypedDict):
    essay : str
    language_feedback:str
    analysis_feedback:str
    clarity_feedback:str
    overall_feedback:str
    individual_scores: Annotated[list[int], operator.add]
    avg_score: float

graph = StateGraph(UPCSState)

def evaluate_language(state:UPCSState):
    prompt = f"Evaluate the language used in the following essay and provide detailed feedback and a score out of 10:\n\n{state['essay']}"
    output = structured_model.invoke(prompt)
    return {"language_feedback":output.feedback, "individual_scores":[output.score]}

def evaluate_analysis(state:UPCSState):
    prompt = f"Evaluate the analysis in the following essay and provide detailed feedback and a score out of 10:\n\n{state['essay']}"
    output = structured_model.invoke(prompt)
    return {"analysis_feedback":output.feedback, "individual_scores":[output.score]}

def evaluate_thought(state:UPCSState):
    prompt = f"Evaluate the clarity of thought in the following essay and provide detailed feedback and a score out of 10:\n\n{state['essay']}"
    output = structured_model.invoke(prompt)
    return {"clarity_feedback":output.feedback, "individual_scores":[output.score]}

def final_evaluation(state: UPCSState):

    # summary feedback
    prompt = f'Based on the following feedbacks create a summarized feedback \n language feedback - {state["language_feedback"]} \n depth of analysis feedback - {state["analysis_feedback"]} \n clarity of thought feedback - {state["clarity_feedback"]}'
    overall_feedback = model.invoke(prompt).content

    # avg calculate
    avg_score = sum(state['individual_scores'])/len(state['individual_scores'])

    return {'overall_feedback': overall_feedback, 'avg_score': avg_score}
    

graph.add_node("evaluate_language", evaluate_language)
graph.add_node("evaluate_analysis", evaluate_analysis)
graph.add_node("evaluate_thought", evaluate_thought)
graph.add_node("final_evaluation", final_evaluation)

graph.add_edge(START, "evaluate_language")
graph.add_edge(START, "evaluate_analysis")
graph.add_edge(START, "evaluate_thought")
graph.add_edge("evaluate_language", "final_evaluation")
graph.add_edge("evaluate_analysis", "final_evaluation")
graph.add_edge("evaluate_thought", "final_evaluation")

graph.add_edge("final_evaluation", END)

workflow = graph.compile()

input_state = {"essay": essay}

output_state = workflow(input_state)

print(output_state)
"""

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import operator

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V3.2",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

# ---------------- Schema ---------------- #

class EvaluationSchema(BaseModel):
    feedback: str = Field(description="Detailed Feedback for the essay")
    score: int = Field(description="Score out of 10", ge=0, le=10)

parser = JsonOutputParser(pydantic_object=EvaluationSchema)

# Create reusable prompt template
evaluation_prompt = PromptTemplate(
    template="""
You are an expert essay evaluator.

{format_instructions}

Evaluate the following essay:

{essay}
""",
    input_variables=["essay"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

# Chain
evaluation_chain = evaluation_prompt | model | parser

essay = """Laptop computers come in a variety of configurations. Most normal components of a laptop, must be manufactured differently than their desktop equivalents due to the components needing to be smaller and able to perform the same functions with less space and power. Because of this, laptop computers are normally more expensive than equivalently desktop systems due to the higher expense of manufacturing.

Laptops are convenient but also have disadvantages compared to desktops. Laptop computers are difficult to repair, upgrade or modify. While storage drives and RAM are usually accessible because these are the things you will most likely upgrade, it is often difficult to modify or replace your CPU, graphics chip or motherboard. These jobs will usually require professional technician.

Additionally, while in a desktop computer the possible configurations are almost unlimited, laptop configurations are very limited to those provided by laptop manufacturers. 

Laptops have lower space requirements than desktops. Because a laptop is a complete computer, you aren’t dependent on peripherals like mouse, keyboard and monitor, although you can easily add these things and even plug your laptop into a larger monitor or TV. They are far more portable than desktop PCs, perfect for students and mobile professionals if they need to access email or Internet while away from their home."""

# ---------------- State ---------------- #

class UPCSState(TypedDict):
    essay: str
    language_feedback: str
    analysis_feedback: str
    clarity_feedback: str
    overall_feedback: str
    individual_scores: Annotated[list[int], operator.add]
    avg_score: float

graph = StateGraph(UPCSState)

# ---------------- Nodes ---------------- #

def evaluate_language(state: UPCSState):
    result = evaluation_chain.invoke({"essay": state["essay"]})
    return {
        "language_feedback": result["feedback"],
        "individual_scores": [result["score"]],
    }

def evaluate_analysis(state: UPCSState):
    result = evaluation_chain.invoke({"essay": state["essay"]})
    return {
        "analysis_feedback": result["feedback"],
        "individual_scores": [result["score"]],
    }

def evaluate_thought(state: UPCSState):
    result = evaluation_chain.invoke({"essay": state["essay"]})
    return {
        "clarity_feedback": result["feedback"],
        "individual_scores": [result["score"]],
    }

def final_evaluation(state: UPCSState):

    summary_prompt = f"""
Based on the following feedbacks create a summarized feedback:

Language Feedback:
{state["language_feedback"]}

Analysis Feedback:
{state["analysis_feedback"]}

Clarity Feedback:
{state["clarity_feedback"]}
"""

    overall_feedback = model.invoke(summary_prompt).content
    avg_score = sum(state["individual_scores"]) / len(state["individual_scores"])

    return {
        "overall_feedback": overall_feedback,
        "avg_score": avg_score,
    }

# ---------------- Graph ---------------- #

graph.add_node("evaluate_language", evaluate_language)
graph.add_node("evaluate_analysis", evaluate_analysis)
graph.add_node("evaluate_thought", evaluate_thought)
graph.add_node("final_evaluation", final_evaluation)

graph.add_edge(START, "evaluate_language")
graph.add_edge(START, "evaluate_analysis")
graph.add_edge(START, "evaluate_thought")

graph.add_edge("evaluate_language", "final_evaluation")
graph.add_edge("evaluate_analysis", "final_evaluation")
graph.add_edge("evaluate_thought", "final_evaluation")

graph.add_edge("final_evaluation", END)

workflow = graph.compile()

input_state = {"essay": essay}
output_state = workflow.invoke(input_state)

print(output_state["overall_feedback"])
print(output_state["avg_score"])