import os
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import List, Optional

class JobRequirements(BaseModel):
    required_skills: List[str] = Field(description="List of mandatory technical skills")
    preferred_skills: List[str] = Field(description="List of nice-to-have skills")
    experience_level: str = Field(description="Required years of experience or seniority level")
    role_responsibilities: List[str] = Field(description="Key responsibilities of the role")

class JDExtractor:
    def __init__(self):
        # Using Ollama (Local LLM)
        try:
            self.llm = ChatOllama(model="llama3", temperature=0)
        except Exception as e:
            print(f"Error initializing Ollama: {e}")
            self.llm = None

    def extract(self, jd_text: str) -> JobRequirements:
        if not self.llm:
            # Fallback for testing without API Key
            return JobRequirements(
                required_skills=["Python (Mock)", "FastAPI (Mock)"],
                preferred_skills=["AWS (Mock)"],
                experience_level="5+ years (Mock)",
                role_responsibilities=["Build APIs (Mock)"]
            )

        structured_llm = self.llm.with_structured_output(JobRequirements)
        
        system = "You are an expert technical recruiter. Extract the key requirements from the job description."
        prompt = ChatPromptTemplate.from_messages([
            ("system", system),
            ("human", "{jd_text}"),
        ])
        
        chain = prompt | structured_llm
        return chain.invoke({"jd_text": jd_text})

if __name__ == "__main__":
    # Test
    # from dotenv import load_dotenv
    # load_dotenv()
    
    with open("data/job_descriptions/senior_python_dev.txt", "r") as f:
        jd_text = f.read()
    
    extractor = JDExtractor()
    reqs = extractor.extract(jd_text)
    print(reqs)
