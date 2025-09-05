import os
import pickle
import re
import base64
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from rich.console import Console
from rank_bm25 import BM25Okapi
import requests
import html2text
from langchain_core.documents import Document
from slack_sdk import WebClient
from dotenv import load_dotenv
from datetime import datetime, timedelta
import time

# Load .env file
load_dotenv()

CHROMA_DIR = "chroma_db"
EMBED_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
BM25_INDEX_PATH = "bm25_index.pkl"
DOCS_DIR = "docs"
GITHUB_API_BASE = "https://api.github.com"
CONFLUENCE_API_BASE = os.getenv("CONFLUENCE_URL", "https://your-domain.atlassian.net") + "/wiki/rest/api"

console = Console()

def fetch_github_readme(owner: str, repo: str, token: str = None):
    """Fetch README from a GitHub repo."""
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/readme"
    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        data = response.json()
        content = base64.b64decode(data["content"]).decode("utf-8")
        return Document(
            page_content=content,
            metadata={"source": f"github://{owner}/{repo}/README.md", "type": "readme"}
        )
    except requests.RequestException as e:
        console.print(f"[bold red]Error fetching README for {owner}/{repo}: {e}[/bold red]")
        return None

def fetch_github_issues(owner: str, repo: str, token: str = None, state: str = "open"):
    """Fetch issues from a GitHub repo."""
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/issues"
    params = {"state": state, "per_page": 100}
    documents = []
    try:
        response = requests.get(url, headers=headers, params=params)
        response.raise_for_status()
        issues = response.json()
        for issue in issues:
            content = f"Issue #{issue['number']}: {issue['title']}\n{issue['body'] or ''}"
            documents.append(Document(
                page_content=content,
                metadata={
                    "source": f"github://{owner}/{repo}/issues/{issue['number']}",
                    "type": "issue",
                    "state": state,
                    "number": issue["number"],
                    "created_at": issue["created_at"]
                }
            ))
        return documents
    except requests.RequestException as e:
        console.print(f"[bold red]Error fetching issues for {owner}/{repo}: {e}[/bold red]")
        return []

def fetch_confluence_page(space_key: str, page_id: str, user: str, token: str):
    """Fetch a Confluence page by space key and page ID."""
    headers = {
        "Accept": "application/json",
        "Authorization": f"Basic {base64.b64encode(f'{user}:{token}'.encode()).decode('utf-8')}"
    }
    url = f"{CONFLUENCE_API_BASE}/content/{page_id}?expand=body.storage,space"
    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()
        data = response.json()
        html_content = data["body"]["storage"]["value"]
        title = data["title"]
        space = data["space"]["key"]
        converter = html2text.HTML2Text()
        converter.ignore_links = True
        converter.ignore_images = True
        content = converter.handle(html_content)
        return Document(
            page_content=f"Title: {title}\n{content}",
            metadata={
                "source": f"confluence/{space}/{page_id}",
                "type": "confluence_page",
                "title": title,
                "space_key": space
            }
        )
    except requests.RequestException as e:
        console.print(f"[bold red]Error fetching Confluence page {page_id} in space {space_key}: {e}[/bold red]")
        return None

def fetch_slack_messages(channel_name: str, token: str):
    """Fetch messages from a Slack channel for the last 24 hours."""
    client = WebClient(token=token)
    try:
        # Get channel ID
        channels = client.conversations_list(types="public_channel,private_channel")["channels"]
        channel_id = next((c["id"] for c in channels if c["name"] == channel_name.lstrip("#")), None)
        if not channel_id:
            console.print(f"[bold red]Channel {channel_name} not found[/bold red]")
            return []

        # Fetch messages from last 24 hours
        yesterday = (datetime.now() - timedelta(days=1)).timestamp()
        result = client.conversations_history(
            channel=channel_id,
            oldest=str(yesterday),
            limit=100  # Max 100 messages per request
        )
        messages = result["messages"]
        documents = []
        for msg in messages:
            if "text" in msg and msg["text"].strip():
                user_id = msg.get("user", "unknown")
                try:
                    user_info = client.users_info(user=user_id)
                    username = user_info["user"]["name"] if user_info["ok"] else "unknown"
                except:
                    username = "unknown"
                timestamp = datetime.fromtimestamp(float(msg["ts"])).isoformat()
                content = f"User: {username}\nMessage: {msg['text']}"
                documents.append(Document(
                    page_content=content,
                    metadata={
                        "source": f"slack/{channel_name}/{msg['ts']}",
                        "type": "slack_message",
                        "channel": channel_name,
                        "user": username,
                        "timestamp": timestamp
                    }
                ))
        return documents
    except Exception as e:
        console.print(f"[bold red]Error fetching Slack messages for {channel_name}: {e}[/bold red]")
        return []

def add_document(file_path: str):
    """Add a PDF document to the vector store."""
    if not file_path.endswith(".pdf"):
        return False, "Only PDF files are supported"
    loader = PyPDFLoader(file_path)
    try:
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=150,
            chunk_overlap=20,
            separators=["\nQ: ", "\nA: ", "\n\n", "\n", " ", ""]
        )
        chunks = text_splitter.split_documents(docs)
        embedding_model = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME, model_kwargs={"device": "mps"})
        Chroma.from_documents(chunks, embedding_model, persist_directory=CHROMA_DIR)
        update_bm25_index(chunks)
        return True, f"Added {len(chunks)} chunks from {file_path}"
    except Exception as e:
        return False, f"Error processing {file_path}: {e}"

def add_github_data(owner: str, repo: str, token: str = None):
    """Add GitHub README and issues to the vector store."""
    embedding_model = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME, model_kwargs={"device": "mps"})
    db = Chroma(persist_directory=CHROMA_DIR, embedding_function=embedding_model)
    
    readme_doc = fetch_github_readme(owner, repo, token)
    chunks = []
    if readme_doc:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=150,
            chunk_overlap=20,
            separators=["\n\n", "\n", " ", ""]
        )
        readme_chunks = text_splitter.split_documents([readme_doc])
        chunks.extend(readme_chunks)
    
    issue_docs = fetch_github_issues(owner, repo, token, state="open")
    issue_chunks = text_splitter.split_documents(issue_docs)
    chunks.extend(issue_chunks)
    
    if chunks:
        db.add_documents(chunks)
        update_bm25_index(chunks)
        console.print(f"[bold green]Added {len(chunks)} chunks from GitHub repo {owner}/{repo}[/bold green]")
        return True, f"Added {len(chunks)} chunks from {owner}/{repo}"
    return False, f"No data fetched from {owner}/{repo}"

def add_confluence_data(space_key: str, page_id: str, user: str, token: str):
    """Add Confluence page content to the vector store."""
    embedding_model = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME, model_kwargs={"device": "mps"})
    db = Chroma(persist_directory=CHROMA_DIR, embedding_function=embedding_model)
    
    page_doc = fetch_confluence_page(space_key, page_id, user, token)
    if not page_doc:
        return False, f"No data fetched for page {page_id} in space {space_key}"
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents([page_doc])
    
    if chunks:
        db.add_documents(chunks)
        update_bm25_index(chunks)
        console.print(f"[bold green]Added {len(chunks)} chunks from Confluence page {page_id} in space {space_key}[/bold green]")
        return True, f"Added {len(chunks)} chunks from {space_key}/{page_id}"
    return False, f"No chunks created for page {page_id} in space {space_key}"

def add_slack_data(channel_name: str, token: str):
    """Add Slack channel messages to the vector store."""
    embedding_model = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME, model_kwargs={"device": "mps"})
    db = Chroma(persist_directory=CHROMA_DIR, embedding_function=embedding_model)
    
    message_docs = fetch_slack_messages(channel_name, token)
    if not message_docs:
        return False, f"No messages fetched for channel {channel_name}"
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(message_docs)
    
    if chunks:
        db.add_documents(chunks)
        update_bm25_index(chunks)
        console.print(f"[bold green]Added {len(chunks)} chunks from Slack channel {channel_name}[/bold green]")
        return True, f"Added {len(chunks)} chunks from {channel_name}"
    return False, f"No chunks created for channel {channel_name}"

def update_bm25_index(chunks):
    """Update BM25 index with new chunks."""
    try:
        with open(BM25_INDEX_PATH, "rb") as f:
            bm25, existing_chunks = pickle.load(f)
    except FileNotFoundError:
        bm25, existing_chunks = None, []
    existing_chunks.extend(chunks)
    tokenized_chunks = [doc.page_content.split() for doc in existing_chunks]
    bm25 = BM25Okapi(tokenized_chunks)
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump((bm25, existing_chunks), f)

def build_vector_store():
    """Build vector store from documents in DOCS_DIR."""
    if not os.path.exists(DOCS_DIR):
        os.makedirs(DOCS_DIR)
    embedding_model = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME, model_kwargs={"device": "mps"})
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=150,
        chunk_overlap=20,
        separators=["\nQ: ", "\nA: ", "\n\n", "\n", " ", ""]
    )
    all_chunks = []
    for file_path in Path(DOCS_DIR).glob("*.pdf"):
        loader = PyPDFLoader(str(file_path))
        docs = loader.load()
        chunks = text_splitter.split_documents(docs)
        all_chunks.extend(chunks)
    if all_chunks:
        Chroma.from_documents(all_chunks, embedding_model, persist_directory=CHROMA_DIR)
        update_bm25_index(all_chunks)
        console.print(f"[bold green]Stored {len(all_chunks)} chunks in ChromaDB at {CHROMA_DIR} and BM25 index at {BM25_INDEX_PATH}[/bold green]")
    else:
        console.print("[bold yellow]No documents found in docs/[/bold yellow]")

if __name__ == "__main__":
    console.print("[bold blue]📄 Loading documents and building vector store...[/bold blue]")
    build_vector_store()
    console.print(f"[bold green]✅ Stored chunks in ChromaDB at {CHROMA_DIR} and BM25 index at {BM25_INDEX_PATH}[/bold green]")