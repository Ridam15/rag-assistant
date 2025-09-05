import streamlit as st
import requests
import os
from pathlib import Path
import json
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# FastAPI endpoint
API_BASE_URL = "http://127.0.0.1:8000"

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "sidebar_open" not in st.session_state:
    st.session_state.sidebar_open = True

# Custom CSS
st.markdown("""
    <style>
    .stTextInput > div > div > input {
        border: 2px solid #0066cc;
        border-radius: 5px;
    }
    .stButton > button {
        background-color: #0066cc;
        color: white;
        border-radius: 5px;
        padding: 8px 16px;
    }
    .stButton > button:hover {
        background-color: #0052a3;
    }
    .chat-message {
        padding: 10px;
        border-radius: 5px;
        margin-bottom: 10px;
    }
    .user-message {
        background-color: #e6f3ff;
        border-left: 4px solid #0066cc;
    }
    .assistant-message {
        background-color: #f0f2f6;
        border-left: 4px solid #262730;
    }
    .chunk-expander {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 5px;
    }
    </style>
""", unsafe_allow_html=True)

# Title and instructions
st.title("RAG Assistant Chatbot")
st.markdown("Ask questions about your data (PDFs, GitHub, Confluence, Slack) and view responses with relevant sources.")

# Sidebar for data ingestion
with st.sidebar:
    st.header("Manage Data Sources")
    
    if st.button("Toggle Sidebar"):
        st.session_state.sidebar_open = not st.session_state.sidebar_open
    
    if st.session_state.sidebar_open:
        # PDF Upload
        st.subheader("Upload PDF")
        uploaded_file = st.file_uploader("Choose a PDF file", type="pdf", key="pdf_uploader")
        if uploaded_file:
            with st.spinner("Uploading PDF..."):
                files = {"file": (uploaded_file.name, uploaded_file, "application/pdf")}
                response = requests.post(f"{API_BASE_URL}/upload", files=files)
                if response.status_code == 200:
                    st.success(response.json().get("message", "PDF uploaded successfully"))
                else:
                    st.error(f"Error: {response.json().get('detail', 'Failed to upload PDF')}")

        # GitHub Data
        st.subheader("Add GitHub Repo")
        github_owner = st.text_input("GitHub Owner", placeholder="e.g., octokit", key="github_owner")
        github_repo = st.text_input("GitHub Repo", placeholder="e.g., octokit.rb", key="github_repo")
        if st.button("Add GitHub Data"):
            if github_owner and github_repo:
                with st.spinner("Fetching GitHub data..."):
                    response = requests.post(f"{API_BASE_URL}/github", json={"owner": github_owner, "repo": github_repo})
                    if response.status_code == 200:
                        st.success(response.json().get("message", "GitHub data added"))
                    else:
                        st.error(f"Error: {response.json().get('detail', 'Failed to add GitHub data')}")
            else:
                st.error("Please provide both owner and repo")

        # Confluence Data
        st.subheader("Add Confluence Page")
        confluence_space = st.text_input("Confluence Space Key", placeholder="e.g., TEAM", key="confluence_space")
        confluence_page_id = st.text_input("Confluence Page ID", placeholder="e.g., 123456", key="confluence_page")
        if st.button("Add Confluence Data"):
            if confluence_space and confluence_page_id:
                with st.spinner("Fetching Confluence data..."):
                    response = requests.post(f"{API_BASE_URL}/confluence", json={"space_key": confluence_space, "page_id": confluence_page_id})
                    if response.status_code == 200:
                        st.success(response.json().get("message", "Confluence data added"))
                    else:
                        st.error(f"Error: {response.json().get('detail', 'Failed to add Confluence data')}")
            else:
                st.error("Please provide both space key and page ID")

        # Slack Data
        st.subheader("Add Slack Channel")
        slack_channel = st.text_input("Slack Channel", placeholder="e.g., #all-rag", key="slack_channel")
        if st.button("Add Slack Data"):
            if slack_channel:
                with st.spinner("Fetching Slack data..."):
                    response = requests.post(f"{API_BASE_URL}/slack", json={"channel_name": slack_channel})
                    if response.status_code == 200:
                        st.success(response.json().get("message", "Slack data added"))
                    else:
                        st.error(f"Error: {response.json().get('detail', 'Failed to add Slack data')}")
            else:
                st.error("Please provide a channel name")

# Chat interface
st.header("Chat with RAG Assistant")

# Clear chat history
if st.button("Clear Chat History"):
    st.session_state.messages = []
    st.rerun()

# Data source selection
source_options = ["All Sources", "PDF", "GitHub", "Confluence", "Slack"]
source_type = st.selectbox("Select Data Source:", source_options, index=0)
source_type_value = source_type.lower() if source_type != "All Sources" else None
if source_type_value == "pdf":
    source_type_value = "pdf"
elif source_type_value == "github":
    source_type_value = "github"
elif source_type_value == "confluence":
    source_type_value = "confluence_page"
elif source_type_value == "slack":
    source_type_value = "slack_message"

# Query input with validation
query = st.text_input("Enter your question:", placeholder="e.g., What were key discussions in #all-rag channel yesterday?", key="query_input")
if st.button("Ask", disabled=not query.strip()):
    if query.strip():
        with st.spinner("Processing query..."):
            response = requests.post(f"{API_BASE_URL}/ask", json={"query": query, "source_type": source_type_value})
            if response.status_code == 200:
                result = response.json()
                st.session_state.messages.append({"role": "user", "content": query})
                st.session_state.messages.append({"role": "assistant", "content": result["answer"]})
                st.session_state.messages.append({"role": "chunks", "content": result["chunks"]})
            else:
                st.error(f"Error: {response.json().get('detail', 'Failed to process query')}")
    else:
        st.error("Please enter a valid question")

# Display chat history
chat_container = st.container()
with chat_container:
    for message in st.session_state.messages:
        if message["role"] == "user":
            with st.chat_message("user", avatar="🧑‍💻"):
                st.markdown(f'<div class="chat-message user-message">{message["content"]}</div>', unsafe_allow_html=True)
        elif message["role"] == "assistant":
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(f'<div class="chat-message assistant-message">{message["content"]}</div>', unsafe_allow_html=True)
        elif message["role"] == "chunks":
            with st.expander(f"Retrieved Chunks ({source_type})", expanded=False):
                for chunk in message["content"]:
                    st.markdown(f"**Source**: {chunk['source']} (Type: {chunk['type']}, Score: {chunk['score']:.2f})")
                    if chunk['type'] == 'slack_message':
                        st.markdown(f"**User**: {chunk.get('user', 'unknown')}, **Timestamp**: {chunk.get('timestamp', 'n/a')}")
                    elif chunk['type'] == 'confluence_page':
                        st.markdown(f"**Title**: {chunk.get('title', 'unknown')}, **Space**: {chunk.get('space_key', 'n/a')}")
                    elif chunk['type'] == 'pdf':
                        st.markdown(f"**Page**: {chunk.get('page', 'n/a')}")
                    st.markdown(f"**Content**: {chunk['content']}")
                st.markdown("", unsafe_allow_html=True)

# Display logs
with st.expander("View Query Logs"):
    log_file = "logs/query_log.txt"
    if os.path.exists(log_file):
        with open(log_file, "r") as f:
            st.text(f.read())
    else:
        st.text("No logs available")

# Auto-scroll to latest message
st.markdown("""
    <script>
    const chatContainer = document.querySelector('.stContainer');
    if (chatContainer) {
        chatContainer.scrollTop = chatContainer.scrollHeight;
    }
    </script>
""", unsafe_allow_html=True)

# Instructions
st.markdown("---")
st.markdown("**Instructions**: Select a data source and enter a question above. Use the sidebar to upload PDFs or add GitHub, Confluence, or Slack data. View logs below.")