import streamlit as st
import os
import pandas as pd
from src.graph import build_graph


st.set_page_config(page_title="AI Agentic Resume Screener", layout="wide")

st.title("🤖 AI-Powered Agentic Resume Screening System")
st.markdown("### Powered by LangChain, LangGraph & RAG")

# Sidebar for Inputs
with st.sidebar:
    st.header("1. Job Description")
    jd_input_method = st.radio("Input Method", ["Paste Text", "Upload File (TXT)"])
    
    jd_text = ""
    if jd_input_method == "Paste Text":
        jd_text = st.text_area("Paste JD Here", height=300, value="Job Title: Senior Python Developer...")
    else:
        uploaded_jd = st.file_uploader("Upload JD", type=["txt"])
        if uploaded_jd:
            jd_text = uploaded_jd.read().decode("utf-8")

    st.header("2. Upload Resumes")
    uploaded_resumes = st.file_uploader("Upload PDF/DOCX Resumes", type=["pdf", "docx"], accept_multiple_files=True)
    
    run_btn = st.button("🚀 Run Screening Agent")

# Main Content
if run_btn:
    if not jd_text:
        st.error("Please provide a Job Description.")
    elif not uploaded_resumes:
        st.error("Please upload at least one resume.")
    else:
        st.info("Starting Agentic Workflow... This may take a moment.")
        
        # Save uploaded resumes temporarily
        upload_dir = "data/uploaded_resumes"
        os.makedirs(upload_dir, exist_ok=True)
        
        # Initialize Graph
        graph = build_graph()
        
        results = []
        progress_bar = st.progress(0)
        
        for idx, uploaded_file in enumerate(uploaded_resumes):
            file_path = os.path.join(upload_dir, uploaded_file.name)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            st.write(f"Processing: **{uploaded_file.name}**...")
            
            # Run Graph
            inputs = {
                "jd_text": jd_text,
                "resume_path": file_path,
                "requirements": {},
                "resume_documents": [],
                "retrieved_context": "",
                "assessment": {}
            }
            
            try:
                final_state = graph.invoke(inputs)
                assessment = final_state["assessment"]
                
                results.append({
                    "Name": uploaded_file.name,
                    "Score": assessment.get("match_score", 0),
                    "Recommendation": assessment.get("recommendation", "N/A"),
                    "Matched Skills": ", ".join(assessment.get("matched_skills", [])),
                    "Missing Skills": ", ".join(assessment.get("missing_skills", [])),
                    "Reasoning": assessment.get("reasoning", "")
                })
            except Exception as e:
                st.error(f"Error processing {uploaded_file.name}: {e}")
            
            progress_bar.progress((idx + 1) / len(uploaded_resumes))
        
        st.success("Screening Complete!")
        
        # Display Results
        if results:
            df = pd.DataFrame(results)
            # Sort by Score desc
            df = df.sort_values(by="Score", ascending=False)
            
            st.subheader("🏆 Leaderboard")
            st.dataframe(df[["Name", "Score", "Recommendation", "Matched Skills", "Missing Skills"]], use_container_width=True)
            
            st.subheader("📝 Detailed Analysis")
            for index, row in df.iterrows():
                with st.expander(f"Details: {row['Name']} (Score: {row['Score']})"):
                    st.write(f"**Recommendation:** {row['Recommendation']}")
                    st.write(f"**Matched Skills:** {row['Matched Skills']}")
                    st.write(f"**Missing Skills:** {row['Missing Skills']}")
                    st.write("**Reasoning:**")
                    st.write(row['Reasoning'])
