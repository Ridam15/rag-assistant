from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
import requests
import logging
from datetime import datetime, timedelta
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from transformers import pipeline
from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError
import html2text
import base64
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

app = FastAPI(title="RAG Assistant API")

# CORS for Streamlit
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://rag-assistant-nemwswau7ur6bqdc9enu79.streamlit.app", "http://localhost:8501", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize logging
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    filename="logs/query_log.txt",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Initialize components
CHROMA_DIR = "chroma_db"
EMBED_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
embedding_model = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME, model_kwargs={"device": "mps"})
vector_store = Chroma(persist_directory=CHROMA_DIR, embedding_function=embedding_model)
text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20, separators=["\n\n", "\n", " ", ""])
html_parser = html2text.HTML2Text()
html_parser.ignore_links = True
html_parser.ignore_images = True

# Initialize BM25Retriever with existing Chroma documents to avoid ZeroDivisionError
initial_docs = vector_store.get().get("documents", [])
bm25_retriever = BM25Retriever.from_texts(initial_docs if initial_docs else ["placeholder"], k=3)

try:
    qa = pipeline("text-generation", model="meta-llama/Llama-3.2-1B-Instruct", device="mps:0", token=os.getenv("HF_TOKEN"))
except Exception as e:
    logger.warning(f"Failed to load Llama-3.2-1B on MPS: {e}. Falling back to flan-t5-base on CPU.")
    qa = pipeline("text2text-generation", model="google/flan-t5-base", device=-1, token=os.getenv("HF_TOKEN"))

slack_client = WebClient(token=os.environ.get("SLACK_TOKEN"))

class QueryRequest(BaseModel):
    query: str
    source_type: str | None = None  # Optional source filter: pdf, github, confluence_page, slack_message

class GitHubRequest(BaseModel):
    owner: str
    repo: str

class ConfluenceRequest(BaseModel):
    space_key: str
    page_id: str

class SlackRequest(BaseModel):
    channel_name: str

def expand_query(query: str):
    """Expand query with synonyms for better retrieval."""
    synonyms = {
        "RAG": ["Retrieval-Augmented Generation", "retrieval-based generation"],
        "vector embedding": ["text embedding", "numerical representation"],
        "Sustainable Development Goals": ["SDGs", "UN goals", "global goals"],
        "climate change": ["global warming", "environmental change"],
        "renewable energy": ["clean energy", "sustainable energy"],
        "issue": ["bug", "ticket", "problem"],
        "readme": ["README.md", "repository description"],
        "meeting notes": ["minutes", "summary", "confluence page", "agenda", "action items"],
        "confluence": ["atlassian", "wiki", "page content"],
        "slack": ["channel", "messages", "discussions", "chat"],
        "key discussions": ["important messages", "main topics", "conversation highlights", "slack messages"]
    }
    expanded = [query]
    for key, syns in synonyms.items():
        if key.lower() in query.lower():
            expanded.extend(syns)
    return " ".join(expanded)

def hybrid_search(query: str, k: int = 3, alpha: float = 0.8, source_type: str | None = None):
    """Combine semantic and keyword search with optional source filter."""
    try:
        semantic_results = vector_store.similarity_search_with_score(query, k=k*2)
        bm25_results = bm25_retriever.get_relevant_documents(query)
        combined = {}
        for doc, score in semantic_results:
            if source_type is None or doc.metadata.get("type") == source_type:
                boost = 1.5 if source_type and doc.metadata.get("type") == source_type and source_type in query.lower() else 1.0
                combined[doc.page_content] = combined.get(doc.page_content, 0) + alpha * (1 / (1 + score)) * boost
        for doc in bm25_results:
            if source_type is None or doc.metadata.get("type") == source_type:
                boost = 1.5 if source_type and doc.metadata.get("type") == source_type and source_type in query.lower() else 1.0
                combined[doc.page_content] = combined.get(doc.page_content, 0) + (1 - alpha) * 1.0 * boost
        sorted_docs = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:k]
        final_results = []
        for content, score in sorted_docs:
            for doc, orig_score in semantic_results + [(doc, 1.0) for doc in bm25_results]:
                if doc.page_content == content:
                    final_results.append((doc, score))
                    break
        if not final_results:
            logger.warning(f"No relevant documents found for query: {query}, source_type: {source_type}")
        return final_results
    except Exception as e:
        logger.error(f"Error in hybrid_search for query '{query}': {str(e)}")
        raise HTTPException(status_code=500, detail=f"Search error: {str(e)}")

def answer_query(query: str, results):
    """Generate a synthesized answer using the LLM and retrieved chunks."""
    try:
        context = "\n".join([f"[{i+1}] {doc.page_content}" for i, (doc, _) in enumerate(results)])
        prompt = f"""Using the provided context, answer the question in one concise sentence, summarizing the information without directly copying the context.

Context:
{context}

Question: {query}
Answer: """
        answer = qa(prompt, max_new_tokens=100, do_sample=True, temperature=0.5)[0]["generated_text"]
        answer = answer.split("Answer:")[-1].strip() if "Answer:" in answer else answer.strip()
        if not answer or answer.lower() == query.lower():
            answer = "No clear answer found in the provided context."
        return answer
    except Exception as e:
        logger.error(f"Error generating answer for query '{query}': {str(e)}")
        raise HTTPException(status_code=500, detail=f"Answer generation error: {str(e)}")

@app.post("/ask")
async def ask_question(request: QueryRequest):
    """Handle query and return answer with retrieved chunks."""
    try:
        expanded_query = expand_query(request.query)
        results = hybrid_search(expanded_query, k=3, source_type=request.source_type)
        answer = answer_query(request.query, results)
        response = {
            "query": request.query,
            "answer": answer,
            "chunks": [
                {
                    "content": doc.page_content,
                    "score": score,
                    "source": doc.metadata.get("source", "unknown"),
                    "type": doc.metadata.get("type", "unknown"),
                    "user": doc.metadata.get("user", "unknown") if doc.metadata.get("type") == "slack_message" else None,
                    "timestamp": doc.metadata.get("timestamp", "n/a") if doc.metadata.get("type") == "slack_message" else None,
                    "title": doc.metadata.get("title", "unknown") if doc.metadata.get("type") == "confluence_page" else None,
                    "space_key": doc.metadata.get("space_key", "n/a") if doc.metadata.get("type") == "confluence_page" else None,
                    "page": doc.metadata.get("page", "n/a") if doc.metadata.get("type") == "pdf" else None
                } for doc, score in results
            ]
        }
        logger.info(f"Query: {request.query}, Source: {request.source_type}, Answer: {answer}, Chunks: {len(results)}")
        return response
    except Exception as e:
        logger.error(f"Error processing query '{request.query}': {str(e)}")
        raise HTTPException(status_code=500, detail=f"Query processing error: {str(e)}")

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Handle PDF upload and add to vector store."""
    try:
        if not file.filename.endswith(".pdf"):
            logger.error(f"Invalid file type uploaded: {file.filename}")
            raise HTTPException(status_code=400, detail="Only PDF files are supported")
        temp_path = f"temp/{file.filename}"
        os.makedirs("temp", exist_ok=True)
        with open(temp_path, "wb") as f:
            f.write(await file.read())
        loader = PyPDFLoader(temp_path)
        pages = loader.load()
        chunks = text_splitter.split_documents(pages)
        for chunk in chunks:
            chunk.metadata["type"] = "pdf"
            chunk.metadata["source"] = file.filename
        vector_store.add_documents(chunks)
        bm25_retriever.add_documents(chunks)
        os.remove(temp_path)
        logger.info(f"Uploaded PDF: {file.filename}, Chunks: {len(chunks)}")
        return {"message": f"Added {len(chunks)} chunks from {file.filename}"}
    except Exception as e:
        logger.error(f"Error uploading PDF {file.filename}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"PDF upload error: {str(e)}")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/github")
async def add_github(request: GitHubRequest):
    """Fetch GitHub repo README and add to vector store."""
    try:
        headers = {"Authorization": f"token {os.environ.get('GITHUB_TOKEN')}", "Accept": "application/vnd.github+json"}
        response = requests.get(f"https://api.github.com/repos/{request.owner}/{request.repo}/readme", headers=headers)
        if response.status_code != 200:
            logger.error(f"GitHub API error: {response.json().get('message', 'Unknown error')}")
            raise HTTPException(status_code=response.status_code, detail=f"GitHub API error: {response.json().get('message', 'Unknown error')}")
        readme_content = base64.b64decode(response.json()["content"]).decode("utf-8")
        chunks = text_splitter.split_documents([Document(page_content=readme_content, metadata={"source": f"github/{request.owner}/{request.repo}/README.md", "type": "github"})])
        vector_store.add_documents(chunks)
        bm25_retriever.add_documents(chunks)
        logger.info(f"Added GitHub repo: {request.owner}/{request.repo}, Chunks: {len(chunks)}")
        return {"message": f"Added {len(chunks)} chunks from {request.owner}/{request.repo}"}
    except Exception as e:
        logger.error(f"Error adding GitHub repo {request.owner}/{request.repo}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"GitHub error: {str(e)}")

@app.post("/confluence")
async def add_confluence(request: ConfluenceRequest):
    """Fetch Confluence page content and add to vector store."""
    try:
        headers = {
            "Authorization": f"Basic {base64.b64encode(f'{os.environ.get('CONFLUENCE_USER')}:{os.environ.get('CONFLUENCE_TOKEN')}'.encode()).decode('utf-8')}",
            "Accept": "application/json"
        }
        response = requests.get(
            f"{os.environ.get('CONFLUENCE_URL')}/rest/api/content/{request.page_id}?expand=body.storage,space",
            headers=headers
        )
        if response.status_code != 200:
            logger.error(f"Confluence API error: {response.json().get('message', 'Unknown error')}")
            raise HTTPException(status_code=response.status_code, detail=f"Confluence API error: {response.json().get('message', 'Unknown error')}")
        page_data = response.json()
        content = html_parser.handle(page_data["body"]["storage"]["value"])
        chunks = text_splitter.split_documents([Document(
            page_content=f"Title: {page_data.get('title', 'unknown')}\n{content}",
            metadata={
                "source": f"confluence/{request.space_key}/{request.page_id}",
                "type": "confluence_page",
                "title": page_data.get("title", "unknown"),
                "space_key": request.space_key
            }
        )])
        vector_store.add_documents(chunks)
        bm25_retriever.add_documents(chunks)
        logger.info(f"Added Confluence page: {request.space_key}/{request.page_id}, Chunks: {len(chunks)}")
        return {"message": f"Added {len(chunks)} chunks from Confluence page {request.page_id}"}
    except Exception as e:
        logger.error(f"Error adding Confluence page {request.space_key}/{request.page_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Confluence error: {str(e)}")

@app.post("/slack")
async def add_slack(request: SlackRequest):
    """Fetch Slack channel messages and add to vector store."""
    try:
        channel_name = request.channel_name.lstrip("#")
        channels_response = slack_client.conversations_list(types="public_channel,private_channel")
        channel = next((c for c in channels_response["channels"] if c["name"] == channel_name), None)
        if not channel:
            logger.error(f"Slack channel not found: {channel_name}")
            raise HTTPException(status_code=404, detail=f"Channel #{channel_name} not found")
        yesterday = (datetime.now() - timedelta(days=1)).timestamp()
        history_response = slack_client.conversations_history(channel=channel["id"], oldest=yesterday, limit=100)
        messages = history_response["messages"]
        documents = []
        for msg in messages:
            if "text" in msg and msg["text"].strip():
                try:
                    user_info = slack_client.users_info(user=msg.get("user", "unknown"))
                    username = user_info["user"]["name"] if user_info["ok"] else "unknown"
                except:
                    username = "unknown"
                documents.append(Document(
                    page_content=f"User: {username}\nMessage: {msg['text']}",
                    metadata={
                        "source": f"slack/#{channel_name}/{msg['ts']}",
                        "type": "slack_message",
                        "user": username,
                        "timestamp": datetime.fromtimestamp(float(msg["ts"])).isoformat()
                    }
                ))
        if not documents:
            logger.warning(f"No messages found in #{channel_name} from last 24 hours")
            raise HTTPException(status_code=404, detail=f"No messages found in #{channel_name}")
        chunks = text_splitter.split_documents(documents)
        vector_store.add_documents(chunks)
        bm25_retriever.add_documents(chunks)
        logger.info(f"Added Slack channel: #{channel_name}, Chunks: {len(chunks)}")
        return {"message": f"Added {len(chunks)} chunks from #{channel_name}"}
    except SlackApiError as e:
        logger.error(f"Slack API error for channel #{channel_name}: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Slack API error: {str(e)}")
    except Exception as e:
        logger.error(f"Error adding Slack channel #{channel_name}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Slack error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)