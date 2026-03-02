"""
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated, Literal
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import operator

load_dotenv()

generation_llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-R1"
)

evaluator_llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-R1"
)

optimizer_llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-R1"
)



#SCHEMA
class TweetEvaluation(BaseModel):
    evaluation: Literal["approved", "needs_improvement"] = Field(..., description="Final evaluation result.")
    feedback: str = Field(..., description="feedback for the tweet.")

parser = JsonOutputParser(pydantic_object=TweetEvaluation)

evaluation_prompt = PromptTemplate(
    template=
You are an expert Twitter content reviewer.

{format_instructions}

Evaluate the following tweet on clarity, engagement, and relevance.

Tweet:
{tweet}
,
    input_variables=["tweet"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

evaluation_chain = evaluation_prompt | evaluator_llm | parser

class TweetState(TypedDict):

    topic:str
    tweet:str
    evaluation: Literal["approved","need_imporvement"]
    feedback:str
    iteration:int
    max_iteration:int


graph = StateGraph(TweetState)

def generate_tweet(state: TweetState) -> TweetState:
    messages = [
        SystemMessage(content="You are a funny and clever Twitter/X influencer."),
        HumanMessage(content=f
Write a short, original, and hilarious tweet on the topic: "{state['topic']}".

Rules:
- Do NOT use question-answer format.
- Max 280 characters.
- Use observational humor, irony, sarcasm, or cultural references.
- Think in meme logic, punchlines, or relatable takes.
- Use simple, day to day english
)
    ]
    response = generation_llm.invoke(messages).content
    return {"tweet": response}

def evaluate_tweet(state: TweetState) -> TweetState:
        
    messages = [
    SystemMessage(content="You are a ruthless, no-laugh-given Twitter critic. You evaluate tweets based on humor, originality, virality, and tweet format."),
    HumanMessage(content=f
Evaluate the following tweet:

Tweet: "{state['tweet']}"

Use the criteria below to evaluate the tweet:

1. Originality – Is this fresh, or have you seen it a hundred times before?  
2. Humor – Did it genuinely make you smile, laugh, or chuckle?  
3. Punchiness – Is it short, sharp, and scroll-stopping?  
4. Virality Potential – Would people retweet or share it?  
5. Format – Is it a well-formed tweet (not a setup-punchline joke, not a Q&A joke, and under 280 characters)?

Auto-reject if:
- It's written in question-answer format (e.g., "Why did..." or "What happens when...")
- It exceeds 280 characters
- It reads like a traditional setup-punchline joke
- Dont end with generic, throwaway, or deflating lines that weaken the humor (e.g., “Masterpieces of the auntie-uncle universe” or vague summaries)

### Respond ONLY in structured format:
- evaluation: "approved" or "needs_improvement"  
- feedback: One paragraph explaining the strengths and weaknesses 
)
]
    result = evaluation_chain.invoke({
        "tweet": state["tweet"]
    })
    return {
        "evaluation": result["evaluation"],
        "feedback": result["feedback"]
    }

def optimize_tweet(state: TweetState) -> TweetState:
    messages = [
        SystemMessage(content="You punch up tweets for virality and humor based on given feedback."),
        HumanMessage(content=f
Improve the tweet based on this feedback:
"{state['feedback']}"

Topic: "{state['topic']}"
Original Tweet:
{state['tweet']}

Re-write it as a short, viral-worthy tweet. Avoid Q&A style and stay under 280 characters.
)
    ]

    response = optimizer_llm.invoke(messages).content
    iteration = state["iteration"] + 1
    return {
        "tweet": response,
        "iteration": iteration
    }

def route_evaluation(state: TweetState) -> str:
    if state["evaluation"] == "approved":
        return "approved"
    elif state["iteration"] >= state["max_iteration"]:
        return "approved"
    else:
        return "needs_improvement"


graph.add_node("generate_tweet", generate_tweet)
graph.add_node("evaluate_tweet", evaluate_tweet)
graph.add_node("optimize_tweet", optimize_tweet)

graph.add_edge(START, "generate_tweet")
graph.add_edge("generate_tweet", "evaluate_tweet")

graph.add_conditional_edges("evaluate_tweet", route_evaluation, {"approved":END, "needs_improvement":"optimize_tweet"})

graph.add_edge("optimize_tweet", "evaluate_tweet")

workflow = graph.compile()

inital_state = {
    "topic": "The struggles of working from home",
    "iteration": 1,
    "max_iteration": 3
}

result = workflow.invoke(inital_state)
print(result)
"""

# =========================
# IMPORTS
# =========================

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Literal
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()


# =========================
# LLM SETUP
# =========================

def create_chat_llm():
    return ChatHuggingFace(
        llm=HuggingFaceEndpoint(
            repo_id="deepseek-ai/DeepSeek-R1",
            task="conversational"
        )
    )

generation_llm = create_chat_llm()
evaluator_llm = create_chat_llm()
optimizer_llm = create_chat_llm()


# =========================
# SCHEMA FOR EVALUATION
# =========================

class TweetEvaluation(BaseModel):
    evaluation: Literal["approved", "needs_improvement"] = Field(
        ..., description="Final evaluation result."
    )
    feedback: str = Field(
        ..., description="Detailed feedback for improving the tweet."
    )


parser = JsonOutputParser(pydantic_object=TweetEvaluation)


# =========================
# EVALUATION PROMPT
# =========================

evaluation_prompt = PromptTemplate(
    template="""
You are a ruthless, no-laugh-given Twitter critic.

{format_instructions}

Evaluate the following tweet based on:

1. Originality  
2. Humor  
3. Punchiness  
4. Virality Potential  
5. Format (Not Q&A, not setup-punchline joke, under 280 characters)

Auto-reject if:
- It is written in question-answer format
- It exceeds 280 characters
- It reads like a traditional joke
- It ends with weak or generic lines

Tweet:
{tweet}
""",
    input_variables=["tweet"],
    partial_variables={"format_instructions": parser.get_format_instructions()},
)

evaluation_chain = evaluation_prompt | evaluator_llm | parser


# =========================
# STATE DEFINITION
# =========================

class TweetState(TypedDict):
    topic: str
    tweet: str
    evaluation: Literal["approved", "needs_improvement"]
    feedback: str
    iteration: int
    max_iteration: int


# =========================
# GRAPH INITIALIZATION
# =========================

graph = StateGraph(TweetState)


# =========================
# NODE 1: GENERATE TWEET
# =========================

def generate_tweet(state: TweetState) -> TweetState:
    messages = [
        SystemMessage(content="You are a funny and clever Twitter/X influencer."),
        HumanMessage(content=f"""
Write a short, original, and hilarious tweet on the topic: "{state['topic']}".

Rules:
- No Q&A format
- Under 280 characters
- Observational humor or sarcasm
- Meme-style punchline
- Simple everyday English
""")
    ]

    response = generation_llm.invoke(messages).content

    return {
        "tweet": response
    }


# =========================
# NODE 2: EVALUATE TWEET
# =========================

def evaluate_tweet(state: TweetState) -> TweetState:
    result = evaluation_chain.invoke({
        "tweet": state["tweet"]
    })

    return {
        "evaluation": result["evaluation"],
        "feedback": result["feedback"]
    }


# =========================
# NODE 3: OPTIMIZE TWEET
# =========================

def optimize_tweet(state: TweetState) -> TweetState:
    messages = [
        SystemMessage(content="You improve tweets for virality and humor."),
        HumanMessage(content=f"""
Improve the tweet based on this feedback:

Feedback:
{state['feedback']}

Topic:
{state['topic']}

Original Tweet:
{state['tweet']}

Rewrite it as a stronger, viral-worthy tweet.
Avoid Q&A style.
Under 280 characters.
""")
    ]

    response = optimizer_llm.invoke(messages).content

    return {
        "tweet": response,
        "iteration": state["iteration"] + 1
    }


# =========================
# ROUTING LOGIC
# =========================

def route_evaluation(state: TweetState) -> str:
    if state["evaluation"] == "approved":
        return "approved"

    if state["iteration"] >= state["max_iteration"]:
        return "approved"

    return "needs_improvement"


# =========================
# BUILD GRAPH
# =========================

graph.add_node("generate_tweet", generate_tweet)
graph.add_node("evaluate_tweet", evaluate_tweet)
graph.add_node("optimize_tweet", optimize_tweet)

graph.add_edge(START, "generate_tweet")
graph.add_edge("generate_tweet", "evaluate_tweet")

graph.add_conditional_edges(
    "evaluate_tweet",
    route_evaluation,
    {
        "approved": END,
        "needs_improvement": "optimize_tweet"
    }
)

graph.add_edge("optimize_tweet", "evaluate_tweet")

workflow = graph.compile()


# =========================
# INITIAL STATE
# =========================

initial_state = {
    "topic": "The struggles of working from home",
    "tweet": "",
    "evaluation": "needs_improvement",
    "feedback": "",
    "iteration": 0,
    "max_iteration": 3
}


# =========================
# RUN WORKFLOW
# =========================

result = workflow.invoke(initial_state)

print("\nFinal Tweet:\n", result["tweet"])
print("\nEvaluation:", result["evaluation"])
print("\nIterations Used:", result["iteration"])