import os
from typing import List
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

class ResumeVectorStore:
    def __init__(self):
        # Use a lightweight local embedding model
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vector_store = None

    def index_resumes(self, documents: List[Document]):
        """
        Creates a FAISS index from the resume documents.
        """
        if not documents:
            print("No documents to index.")
            return

        # Splitting documents might be useful for long resumes, 
        # but for now we index the whole resume content or large chunks check
        # For better granularity, we could use a TextSplitter here.
        
        # Let's use a simple character splitter for safety
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(documents)
        
        print(f"Indexing {len(chunks)} chunks from {len(documents)} resumes...")
        self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        print("Indexing complete.")

    def retrieve_relevant(self, query: str, k: int = 5) -> List[Document]:
        """
        Retrieves the top k most relevant resume chunks for the given query.
        """
        if not self.vector_store:
            print("Vector store not initialized. Index resumes first.")
            return []
            
        return self.vector_store.similarity_search(query, k=k)

if __name__ == "__main__":
    # Test
    from resume_parser import ResumeParser
    
    parser = ResumeParser()
    docs = parser.load_resumes("data/resumes")
    
    store = ResumeVectorStore()
    store.index_resumes(docs)
    
    results = store.retrieve_relevant("Python and FastAPI", k=2)
    for res in results:
        print(f"Match: {res.metadata['source']} - {res.page_content[:50]}...")
