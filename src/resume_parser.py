import os
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader

class ResumeParser:
    def __init__(self):
        pass

    def load_resumes(self, directory: str) -> List[Document]:
        """
        Loads all PDF and DOCX files from the given directory.
        Returns a list of LangChain Documents.
        """
        documents = []
        if not os.path.exists(directory):
            print(f"Directory not found: {directory}")
            return documents

        for filename in os.listdir(directory):
            filepath = os.path.join(directory, filename)
            if filename.lower().endswith(".pdf"):
                try:
                    loader = PyPDFLoader(filepath)
                    docs = loader.load()
                    # Combine pages into one document per resume to simplify
                    full_text = "\n".join([d.page_content for d in docs])
                    documents.append(Document(page_content=full_text, metadata={"source": filename}))
                except Exception as e:
                    print(f"Error loading {filename}: {e}")
            elif filename.lower().endswith(".docx"):
                try:
                    loader = Docx2txtLoader(filepath)
                    docs = loader.load()
                    documents.extend(docs)
                except Exception as e:
                    print(f"Error loading {filename}: {e}")
        
        return documents

if __name__ == "__main__":
    # Test
    parser = ResumeParser()
    docs = parser.load_resumes("data/resumes")
    print(f"Loaded {len(docs)} resumes.")
