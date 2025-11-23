import streamlit as st
from pathlib import Path

st.set_page_config(page_title="Multimodal RAG Demo", layout="wide")

st.title("Multimodal RAG — Demo")

with st.sidebar:
    st.header("Controls")
    model = st.selectbox("LLM Model", ["OpenAI (via API)"])
    top_k = st.slider("Retrieve top-K", 1, 10, 5)

col1, col2 = st.columns([2, 1])

with col1:
    query = st.text_area("Enter your question", height=120)
    uploaded = st.file_uploader("Or upload an image for visual query", type=["png", "jpg", "jpeg"])
    if st.button("Search / Generate"):
        st.info("This demo scaffold will call the retrieval + LLM pipeline once implemented.")

with col2:
    st.header("Retrieved Chunks")
    st.info("Results will appear here after retrieval is implemented.")

st.markdown("---")
st.caption("Scaffold UI: connect this to `src` pipeline functions to run end-to-end.")
