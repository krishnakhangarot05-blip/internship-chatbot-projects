# This file is responsible for:
# 1. Fetching text from URLs and local PDF/txt files
# 2. Splitting text into small chunks
# 3. Converting chunks into vector embeddings
# 4. Storing those vectors in ChromaDB

import os
import json
import hashlib
import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb


DOCS_FOLDER = "docs"                          
SOURCES_FILE = "knowledge_sources.json"       
CHUNK_SIZE = 1000                              
CHUNK_OVERLAP = 100                            

# Load embedding model
# This model converts text → numbers (vectors) so ChromaDB can store and search them
print("Loading embedding model...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")  # small, fast, good quality

# Connect to ChromaDB 
# ChromaDB stores our vectors locally in a folder called chroma_store
client = chromadb.PersistentClient(path="chroma_store")
collection = client.get_or_create_collection("knowledge_base")


# Helper: Split text into chunks
# Why? Because embedding models work better on small pieces of text
# and we want to retrieve only the relevant piece, not the whole document
def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap  # overlap ensures we don't cut mid-sentence
    return chunks


# Helper: Generate unique ID for each chunk
# ChromaDB needs a unique ID per document. We use MD5 hash of the text.
def make_id(text):
    return hashlib.md5(text.encode()).hexdigest()


# ── Fetch text from a URL ───────────────────────────────────
def fetch_url(url):
    try:
        print(f"  Fetching URL: {url}")
        headers = {"User-Agent": "Mozilla/5.0 (compatible; RAGBot/1.0)"}
        response = requests.get(url, timeout=15, headers=headers)
        soup = BeautifulSoup(response.text, "html.parser")
        
        # For Wikipedia, extract only the main article content
        main_content = soup.find("div", {"id": "mw-content-text"})
        if main_content:
            # Remove unwanted sections
            for tag in main_content(["script", "style", "table", "sup", "span"]):
                tag.decompose()
            text = main_content.get_text(separator=" ", strip=True)
        else:
            for tag in soup(["script", "style"]):
                tag.decompose()
            text = soup.get_text(separator=" ", strip=True)
        
        # Clean up extra whitespace
        text = " ".join(text.split())
        print(f"  Fetched {len(text)} characters")
        return text
    except Exception as e:
        print(f"  Error fetching {url}: {e}")
        return ""

# Fetch text from a local file (txt or pdf)
def fetch_file(filepath):
    try:
        print(f"  Reading file: {filepath}")
        if filepath.endswith(".pdf"):
            reader = PdfReader(filepath)
            return " ".join(page.extract_text() for page in reader.pages if page.extract_text())
        elif filepath.endswith(".txt"):
            with open(filepath, "r", encoding="utf-8") as f:
                return f.read()
    except Exception as e:
        print(f"  Error reading {filepath}: {e}")
    return ""


# Store chunks into ChromaDB
def store_chunks(chunks, source_name):
    if not chunks:
        return
    print(f"  Embedding and storing {len(chunks)} chunks from '{source_name}'...")
    embeddings = embedder.encode(chunks).tolist()  # convert text → vectors
    ids = [make_id(chunk) for chunk in chunks]     # unique ID per chunk

    # upsert = insert if new, update if exists (avoids duplicates)
    collection.upsert(
        documents=chunks,
        embeddings=embeddings,
        ids=ids,
        metadatas=[{"source": source_name}] * len(chunks)
    )
    print(f"  ✅ Stored {len(chunks)} chunks from '{source_name}'")


# Main update function (called by scheduler)
def update_knowledge_base():
    print("\n Updating knowledge base...")

    # 1. Process URLs from knowledge_sources.json
    if os.path.exists(SOURCES_FILE):
        with open(SOURCES_FILE, "r") as f:
            sources = json.load(f)
        for url in sources.get("urls", []):
            text = fetch_url(url)
            if text:
                chunks = chunk_text(text)
                store_chunks(chunks, source_name=url)

    # 2. Process local files from docs/ folder
    if os.path.exists(DOCS_FOLDER):
        for filename in os.listdir(DOCS_FOLDER):
            if filename.endswith(".txt") or filename.endswith(".pdf"):
                filepath = os.path.join(DOCS_FOLDER, filename)
                text = fetch_file(filepath)
                if text:
                    chunks = chunk_text(text)
                    store_chunks(chunks, source_name=filename)

    print(" Knowledge base update complete!\n")


# ── Query function (used by app.py) ────────────────────────
# When user asks a question, we search ChromaDB for the most relevant chunks
def query_knowledge_base(question, top_k=3):
    question_embedding = embedder.encode([question]).tolist()
    results = collection.query(
        query_embeddings=question_embedding,
        n_results=top_k
    )
    # Return the matched text chunks
    return results["documents"][0] if results["documents"] else []