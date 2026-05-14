import os
from langchain_ollama import ChatOllama
from langchain_chroma import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langgraph.graph import StateGraph, END
from typing import TypedDict, List

# 1. Configuration & Setup
llm = ChatOllama(model="llama3.2", temperature=0)
embeddings = OllamaEmbeddings(model="llama3.2")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 2. Define State (The Agent's Memory)
class AgentState(TypedDict):
    question: str
    documents: List[str]
    answer: str
    relevance: str
    attempts: int

# 3. Define Nodes (The Actions)
def retrieve_docs(state: AgentState):
    attempts = state.get("attempts", 0) + 1
    print(f"\n [Attempt {attempts}] Searching for: {state['question']}")
    docs = retriever.invoke(state["question"])
    return {"documents": [d.page_content for d in docs], "attempts": attempts}

def grade_relevance(state: AgentState):
    print("Grading relevance...")
    doc_text = "\n".join(state["documents"])
    prompt = f"""Is this text useful to answer: '{state['question']}'? 
    Answer ONLY 'YES' or 'NO'."""
    score = llm.invoke(prompt).content.strip().upper()
    return {"relevance": "YES" if "YES" in score else "NO"}

def rewrite_query(state: AgentState):
    print("Self-Correction: Re-phrasing search query...")
    prompt = f"The previous search failed. Provide a simple natural language search query to find information about: {state['question']}. Reply ONLY with the query."
    new_query = llm.invoke(prompt).content.strip()
    return {"question": new_query}

def generate_answer(state: AgentState):
    print("Generating final compliance report...")
    prompt = f"Using ONLY these rules: {state['documents']}, provide a professional answer to: {state['question']}"
    return {"answer": llm.invoke(prompt).content}

# 4. The Decision Logic (The "Router")
def check_loop_condition(state: AgentState):
    # STOP if we have a YES or if we've tried 3 times
    if state["relevance"] == "YES" or state["attempts"] >= 3:
        return "generate"
    return "rewrite"

# 5. Build the Graph
workflow = StateGraph(AgentState)
workflow.add_node("retrieve", retrieve_docs)
workflow.add_node("grade", grade_relevance)
workflow.add_node("rewrite", rewrite_query)
workflow.add_node("generate", generate_answer)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "grade")
workflow.add_conditional_edges("grade", check_loop_condition)
workflow.add_edge("rewrite", "retrieve")
workflow.add_edge("generate", END)

app = workflow.compile()

# 6. Run the Test
print("\nCOMPLIANCE AGENT ACTIVE")
# Using a slightly broader query to help the vector search find the "Purpose" section
query = "What are the main purposes of the SYSC sourcebook?" 
inputs = {"question": query, "attempts": 0}

for output in app.stream(inputs):
    for key, value in output.items():
        if key == "generate":
            print(f"\n FINAL ANSWER:\n{value['answer']}")
    