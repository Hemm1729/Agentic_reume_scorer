import os
from typing import List, Optional
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

class ScoreResponse(BaseModel):
    match_score: int = Field(description="Score between 0 and 100 indicating fit")
    matched_skills: List[str] = Field(description="Skills found in the resume that match the JD")
    missing_skills: List[str] = Field(description="Important skills from JD not found in resume")
    reasoning: str = Field(description="Detailed explanation of the score")
    recommendation: str = Field(description="Final recommendation: 'Strong Fit', 'Good Fit', 'Weak Fit', 'No Fit'")

class ScoreAgent:
    def __init__(self):
        # Using Ollama (Local LLM)
        try:
            self.llm = ChatOllama(model="llama3", temperature=0)
        except Exception as e:
            self.llm = None

    def evaluate(self, requirements: dict, retrieved_context: str) -> ScoreResponse:
        """
        Evaluates the candidate based on requirements and retrieved resume sections.
        """
        if not self.llm:
            return ScoreResponse(
                match_score=0,
                matched_skills=[],
                missing_skills=[],
                reasoning="LLM not initialized (Missing API Key)",
                recommendation="Unknown"
            )

        structured_llm = self.llm.with_structured_output(ScoreResponse)
        
        system = """You are an expert technical recruiter using a structured scoring system.
        Evaluate the candidate's fit for the job based ONLY on the provided resume context and job requirements.
        
        CRITICAL INSTRUCTIONS:
        1. Compare the 'CANDIDATE RESUME CONTEXT' against 'JOB REQUIREMENTS'.
        2. Assign a 'match_score' from 0 to 100. 
           - 0-20: Poor fit (Missing most skills)
           - 21-50: Weak fit (Has some skills but missing key ones)
           - 51-79: Good fit (Has most mandatory skills)
           - 80-100: Strong fit (Has all mandatory and some preferred skills)
        3. If the candidate has the mentioned skills, the score MUST be greater than 0. 
        4. Populate 'matched_skills' and 'missing_skills' accurately.
        5. Provide a 'reasoning' and 'recommendation'.
        """
        
        human = """
        JOB REQUIREMENTS:
        {requirements}
        
        CANDIDATE RESUME CONTEXT (Retrieved Segments):
        {context}
        
        Provide a structured evaluation.
        """
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system),
            ("human", human),
        ])
        
        # Format requirements as string for the prompt
        req_str = f"Mandatory: {requirements.get('required_skills')}\nPreferred: {requirements.get('preferred_skills')}\nExperience: {requirements.get('experience_level')}"
        
        chain = prompt | structured_llm
        return chain.invoke({"requirements": req_str, "context": retrieved_context})
