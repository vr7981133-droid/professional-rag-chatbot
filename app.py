import streamlit as st

st.set_page_config(
    page_title="Professional RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Professional RAG Chatbot")

st.write("Welcome to your RAG Chatbot!")

st.sidebar.header("Upload Documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    st.success(f"{len(uploaded_files)} document(s) uploaded successfully!")

question = st.chat_input("Ask a question about your documents")

if question:
    st.chat_message("user").write(question)
    st.chat_message("assistant").write(
        "Your chatbot interface is working. "
        "Connect the RAG retrieval and LLM components to generate answers."
    )
