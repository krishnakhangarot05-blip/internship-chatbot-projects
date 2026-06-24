# rag_pipeline.py
import os
import chromadb
from groq import Groq
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from knowledge_base import ecommerce_knowledge

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Initialize ChromaDB and embedding model
chroma_client = chromadb.Client()
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# Create collection and load knowledge base
collection = chroma_client.get_or_create_collection(name="ecommerce_kb")

def load_knowledge_base():
    existing = collection.count()
    if existing == 0:
        print("Loading knowledge base into ChromaDB...")
        embeddings = embedding_model.encode(ecommerce_knowledge).tolist()
        collection.add(
            documents=ecommerce_knowledge,
            embeddings=embeddings,
            ids=[f"doc_{i}" for i in range(len(ecommerce_knowledge))]
        )
        print(f"Loaded {len(ecommerce_knowledge)} documents!")
    else:
        print(f"Knowledge base already loaded with {existing} documents.")

def retrieve_context(query: str, top_k: int = 3) -> str:
    query_embedding = embedding_model.encode([query]).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k
    )
    # Join top results into one context string
    context = "\n".join(results["documents"][0])
    return context

def generate_response(user_message: str, sentiment_data: dict) -> str:
    # Step 1 — retrieve relevant knowledge
    context = retrieve_context(user_message)

    # Step 2 — build tone instruction from sentiment
    tone = sentiment_data.get("suggested_tone", "professional")
    sentiment = sentiment_data.get("sentiment", "neutral")

    tone_instructions = {
        "urgent":       "The customer is FRUSTRATED. Apologize immediately, be solution-focused, and respond with urgency.",
        "empathetic":   "The customer is UPSET. Acknowledge their feelings first before giving information.",
        "calm":         "The customer is ANXIOUS. Be gentle, reassuring, and patient in your response.",
        "warm":         "The customer is HAPPY. Match their positive energy and be friendly and appreciative.",
        "professional": "The customer is NEUTRAL. Be clear, concise, and professional."
    }

    tone_instruction = tone_instructions.get(tone, tone_instructions["professional"])

    # Step 3 — build system prompt
    system_prompt = f"""
You are a helpful e-commerce customer service assistant.

Tone Instruction: {tone_instruction}
Detected Sentiment: {sentiment}

Use the following knowledge base to answer the customer's question:
{context}

Rules:
- Always follow the tone instruction above
- Keep responses concise and helpful (max 3-4 sentences)
- If the knowledge base does not have the answer, politely say you will escalate to a human agent
- Never make up order details, prices, or policies not in the knowledge base
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ],
        temperature=0.7
    )

    return response.choices[0].message.content.strip()


# ---- TEST ----
if __name__ == "__main__":
    load_knowledge_base()

    from sentiment import analyze_sentiment

    tests = [
        "My order is 10 days late, this is ridiculous!",
        "Thank you, the product is amazing!",
        "What is your return policy?",
    ]

    for msg in tests:
        print(f"\n Customer: {msg}")
        sentiment_data = analyze_sentiment(msg)
        print(f" Sentiment: {sentiment_data['sentiment']} | Tone: {sentiment_data['suggested_tone']}")
        response = generate_response(msg, sentiment_data)
        print(f" Bot: {response}")