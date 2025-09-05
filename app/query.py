import os
import re
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from rich.console import Console
from transformers import pipeline

# Config (must match rag.py)
CHROMA_DIR = "chroma_db"
EMBED_MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"

# Initialize embedding model
embedding_model = HuggingFaceEmbeddings(model_name=EMBED_MODEL_NAME, model_kwargs={"device": "mps"})

# Custom cache for LLM responses
llm_cache = {}

# Load existing vector store
try:
    db = Chroma(persist_directory=CHROMA_DIR, embedding_function=embedding_model)
except Exception as e:
    print(f"Error loading vector store: {e}")
    print("Run 'python app/rag.py' to build the vector store first.")
    exit(1)

# Initialize LLM (Llama-3.2-1B)
try:
    qa = pipeline("text-generation", model="meta-llama/Llama-3.2-1B", device="mps:0", token=os.getenv("HF_TOKEN"))
except Exception as e:
    print(f"Warning: Failed to load Llama-3.2-1B on MPS: {e}")
    print("Falling back to CPU...")
    qa = pipeline("text-generation", model="meta-llama/Llama-3.2-1B", device=-1, token=os.getenv("HF_TOKEN"))

# Initialize rich console
console = Console()

def query_vector_store(query: str, k: int = 3):
    """Search the vector store for top-k similar chunks. Returns (Document, similarity) pairs."""
    results = db.similarity_search_with_score(query, k=k)
    # Convert distances to similarity scores (0 to 1, higher is better)
    similarity_results = [(doc, 1 / (1 + distance)) for doc, distance in results]
    return similarity_results

def answer_query(query: str, results):
    """Generate a synthesized answer using the LLM and retrieved chunks."""
    context = "\n".join([f"[{i+1}] {doc.page_content}" for i, (doc, _) in enumerate(results)])
    prompt = f"""Using the provided context, answer the question in one concise sentence, summarizing the information without directly copying the context.

Context:
{context}

Question: {query}
Answer: """
    # Check custom cache
    if prompt in llm_cache:
        return llm_cache[prompt]
    answer = qa(prompt, max_new_tokens=100, do_sample=True, temperature=0.7)[0]["generated_text"]
    # Extract the answer after "Answer: " and clean up
    answer = answer.split("Answer:")[-1].strip() if "Answer:" in answer else answer.strip()
    answer = re.sub(r'\[\d+\]|\([^)]+\)', '', answer).strip()
    if not answer or answer.lower() == query.lower():
        answer = "No clear answer found in the provided context."
    llm_cache[prompt] = answer
    return answer

def print_results(results, query: str):
    """Print query results with rich formatting."""
    console.rule(f"[bold blue]Query: {query}")
    console.print(f"[bold]📝 Retrieved {len(results)} chunks:[/bold]")
    for i, (doc, score) in enumerate(results, 1):
        content = doc.page_content.strip().replace("\n", " ")
        preview = content[:200] + "..." if len(content) > 200 else content
        console.print(f"[green]Chunk {i}[/green] (score={score:.3f})", style="bold")
        console.print(f"[yellow]Source:[/yellow] {doc.metadata.get('source', 'unknown')}, Page {doc.metadata.get('page', 'n/a')}")
        console.print(preview)
        console.print()
    # Generate and print LLM answer
    answer = answer_query(query, results)
    console.rule("[bold blue]Synthesized Answer")
    console.print(f"[cyan]{answer}[/cyan]")

def mmr_search(query: str, k: int = 3, fetch_k: int = 60, lambda_mult: float = 0.1):
    """Search with MMR for diverse, relevant chunks."""
    results = db.max_marginal_relevance_search(query, k=k, fetch_k=fetch_k, lambda_mult=lambda_mult)
    return results

def print_mmr_results(results, query: str):
    """Print MMR results with rich formatting."""
    console.rule(f"[bold blue]MMR Query: {query}")
    console.print(f"[bold]📝 Retrieved {len(results)} chunks:[/bold]")
    for i, doc in enumerate(results, 1):
        content = doc.page_content.strip().replace("\n", " ")
        preview = content[:200] + "..." if len(content) > 200 else content
        console.print(f"[green]Chunk {i}[/green]", style="bold")
        console.print(f"[yellow]Source:[/yellow] {doc.metadata.get('source', 'unknown')}, Page {doc.metadata.get('page', 'n/a')}")
        console.print(preview)
        console.print()

if __name__ == "__main__":
    # Test queries for both PDFs
    queries = [
        "What is RAG?",
        "What is vector embedding?",
        "What are the Sustainable Development Goals?",
        "How does climate change impact global health?",
        "How can renewable energy contribute to sustainable development?"
    ]
    for query in queries:
        console.print("\n=== Similarity Search ===", style="bold magenta")
        results = query_vector_store(query)
        print_results(results, query)
        console.print("\n=== MMR Search ===", style="bold magenta")
        mmr_results = mmr_search(query)
        print_mmr_results(mmr_results, query)