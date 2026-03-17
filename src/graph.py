from typing import TypedDict, List
from langgraph.graph import StateGraph, END

from langchain_core.documents import Document
from src.jd_extractor import JDExtractor
from src.resume_parser import ResumeParser
from src.vector_store import ResumeVectorStore
from src.rag_scorer import ScoreAgent

class AgentState(TypedDict):
    jd_text: str
    resume_path: str
    requirements: dict
    resume_documents: List[Document]
    retrieved_context: str
    assessment: dict

# Initialize Tools/Agents
jd_extractor = JDExtractor()
resume_parser = ResumeParser()
# VectorStore is instantiated per run or globally? 
# For RAG on specific resume, we might want a fresh index or index all. 
# Let's instantiate fresh for retrieval node to simulate "Retrieving from this resume"
score_agent = ScoreAgent()

def node_extract_requirements(state: AgentState):
    print("--- Extracting Job Requirements ---")
    jd_text = state["jd_text"]
    reqs = jd_extractor.extract(jd_text)
    # Convert Pydantic to dict for state
    return {"requirements": reqs.dict()}

def node_parse_resume(state: AgentState):
    print(f"--- Parsing Resume: {state['resume_path']} ---")
    # ResumeParser loads a directory, but we can make it load a single file if we modify it
    # or just treat the file path as "source" to filter.
    # Let's hack: parse_resumes loads a directory. We can modify it or just pass the directory containing the file.
    # For this specific node, let's assume `resume_path` is the file.
    # We'll use the loader directly here for simplicity or adapt the class.
    
    # Adapting to Reuse ResumeParser logic:
    # We will use the loaders directly here to avoid directory constraint logic or fix ResumeParser.
    # Actually, let's just use the logic from ResumeParser.load_resumes but for single file.
    
    loader = None
    if state["resume_path"].lower().endswith(".pdf"):
        from langchain_community.document_loaders import PyPDFLoader
        loader = PyPDFLoader(state["resume_path"])
    elif state["resume_path"].lower().endswith(".docx"):
        from langchain_community.document_loaders import Docx2txtLoader
        loader = Docx2txtLoader(state["resume_path"])
        
    docs = []
    if loader:
        raw_docs = loader.load()
        full_text = "\\n".join([d.page_content for d in raw_docs])
        docs = [Document(page_content=full_text, metadata={"source": state["resume_path"]})]
    
    return {"resume_documents": docs}

def node_retrieve(state: AgentState):
    print("--- RAG Retrieval ---")
    docs = state["resume_documents"]
    reqs = state["requirements"]
    
    # Query derived from requirements
    query = f"{' '.join(reqs['required_skills'])} {' '.join(reqs['preferred_skills'])}"
    
    vector_store = ResumeVectorStore()
    vector_store.index_resumes(docs)
    
    # Retrieve top chunks context
    relevant_docs = vector_store.retrieve_relevant(query, k=3)
    context = "\\n\\n".join([d.page_content for d in relevant_docs])
    
    return {"retrieved_context": context}

def node_score(state: AgentState):
    print("--- Scoring Candidate ---")
    reqs = state["requirements"]
    context = state["retrieved_context"]
    
    score_response = score_agent.evaluate(reqs, context)
    return {"assessment": score_response.dict()}

def build_graph():
    workflow = StateGraph(AgentState)
    
    workflow.add_node("extract_requirements", node_extract_requirements)
    workflow.add_node("parse_resume", node_parse_resume)
    workflow.add_node("retrieve", node_retrieve)
    workflow.add_node("score", node_score)
    
    # Edges
    workflow.set_entry_point("extract_requirements")
    workflow.add_edge("extract_requirements", "parse_resume")
    workflow.add_edge("parse_resume", "retrieve")
    workflow.add_edge("retrieve", "score")
    workflow.add_edge("score", END)
    
    return workflow.compile()

if __name__ == "__main__":
    # Test
    # from dotenv import load_dotenv
    # load_dotenv()
    
    app = build_graph()
    
    with open("data/job_descriptions/senior_python_dev.txt", "r") as f:
        jd_text = f.read()
        
    resume_path = "data/resumes/alice_python.pdf"
    
    inputs = {
        "jd_text": jd_text,
        "resume_path": resume_path,
        "requirements": {},
        "resume_documents": [],
        "retrieved_context": "",
        "assessment": {}
    }
    
    result = app.invoke(inputs)
    print("Final Score:", result["assessment"])
