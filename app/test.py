import requests

confluence_pages = [
    {"space_key": "RAG", "page_id": "491521"}  # Replace with your space_key and page_id
]
queries = [
    "Summarize meeting notes from Confluence page Meeting Notes",
    "What is RAG?",
    "Summarize open issues in repo octokit/octokit.rb",
    "What is the purpose of the transformers repository?"
]

for page in confluence_pages:
    response = requests.post("http://127.0.0.1:8000/confluence", json=page)
    print(f"Confluence Data for {page['space_key']}/{page['page_id']}:")
    print(response.json())
    print()

for query in queries:
    response = requests.post("http://127.0.0.1:8000/ask", json={"query": query})
    print(f"Query: {query}")
    print(response.json())
    print()