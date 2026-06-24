"""
Step 3 + 4: RAG (Retrieval-Augmented Generation) engine with follow-up
question support. For each user question, we retrieve the most relevant
papers from ChromaDB, then ask Groq's LLM to answer USING those papers
as grounding context, rather than relying on its own internal knowledge.
"""

import os
import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

CHROMA_DIR = "data/chroma_db"
COLLECTION_NAME = "arxiv_cs_cl"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
GROQ_MODEL = "llama-3.3-70b-versatile"

# --- Set up once, reused across every question ---
_client = chromadb.PersistentClient(path=CHROMA_DIR)
_collection = _client.get_collection(COLLECTION_NAME)
_embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
_groq = Groq(api_key=os.environ.get("GROQ_API_KEY"))


def retrieve_papers(query, n_results=5):
    """Semantic search: returns the n_results papers closest in MEANING
    to the query (not just keyword overlap)."""
    query_embedding = _embedder.encode([query]).tolist()
    results = _collection.query(query_embeddings=query_embedding, n_results=n_results)

    papers = []
    for doc_id, doc_text, meta in zip(
        results["ids"][0], results["documents"][0], results["metadatas"][0]
    ):
        papers.append({
            "id": doc_id,
            "title": meta["title"],
            "abstract": doc_text,
            "authors": meta["authors"],
            "update_date": meta["update_date"],
        })
    return papers


def build_context(papers):
    """Formats retrieved papers into a text block to drop into the LLM
    prompt as grounding context."""
    blocks = []
    for i, p in enumerate(papers, start=1):
        blocks.append(
            f"[Paper {i}] \"{p['title']}\" (arXiv:{p['id']}, {p['update_date']})\n"
            f"Authors: {p['authors']}\n"
            f"Abstract: {p['abstract']}"
        )
    return "\n\n".join(blocks)


def contextualize_query(query, chat_history):
    """Rewrites a follow-up question into a standalone question using
    recent conversation history, so retrieval has enough context to
    find the right papers. E.g. 'How does that compare to X?' becomes
    'How does HalluRAG's approach compare to InterrogateLLM?'"""
    if not chat_history:
        return query

    history_text = "\n".join(f"{m['role']}: {m['content']}" for m in chat_history[-4:])
    prompt = (
        "Given the conversation history and a follow-up question, rewrite the "
        "follow-up question into a standalone question that includes any "
        "necessary context (replace words like 'it', 'that', 'this paper' with "
        "what they actually refer to). Output ONLY the rewritten question, "
        "nothing else.\n\n"
        f"Conversation history:\n{history_text}\n\n"
        f"Follow-up question: {query}\n\n"
        "Standalone question:"
    )
    response = _groq.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content.strip()


def ask_expert(query, n_results=5, chat_history=None):
    """
    Main RAG function. `chat_history` is an optional list of past
    {"role": ..., "content": ...} messages -- this lets the model
    correctly handle follow-up questions.
    """
    search_query = contextualize_query(query, chat_history)
    papers = retrieve_papers(search_query, n_results=n_results)
    context = build_context(papers)

    system_prompt = (
        "You are an expert research assistant specializing in NLP and "
        "large language models. Answer using ONLY the paper excerpts "
        "provided below as your source material for facts about specific "
        "papers. Cite papers by their arXiv ID and title when referencing "
        "them. If the provided papers don't contain enough information, "
        "say so honestly rather than guessing.\n\n"
        f"RELEVANT PAPERS:\n{context}"
    )

    messages = [{"role": "system", "content": system_prompt}]
    if chat_history:
        messages.extend(chat_history)
    messages.append({"role": "user", "content": query})

    response = _groq.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=0.3,
    )

    answer = response.choices[0].message.content
    return answer, papers


def summarize_paper(paper):
    """Generates a plain-language summary of a single paper."""
    prompt = (
        "Summarize this research paper in 3-4 simple sentences for someone "
        "learning NLP. Explain WHAT problem it solves and WHY it matters, "
        "avoiding excessive jargon.\n\n"
        f"Title: {paper['title']}\n"
        f"Abstract: {paper['abstract']}"
    )
    response = _groq.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    from context_manager import ConversationManager

    print("=== arXiv NLP Expert (Step 4 test: follow-ups) ===")
    print("Type a question, or 'quit' to exit.\n")

    convo = ConversationManager()

    while True:
        query = input("You: ").strip()
        if query.lower() in ("quit", "exit"):
            break

        convo.add_user_message(query)
        answer, papers = ask_expert(query, chat_history=convo.get_history_for_prompt())
        convo.add_assistant_message(answer)

        print("\n--- Retrieved papers ---")
        for p in papers:
            print(f"  - [{p['id']}] {p['title']}")

        print(f"\nExpert: {answer}\n")