# chatbot.py — Core chatbot logic connecting all modules

import os
from groq import Groq
from dotenv import load_dotenv

from data_loader import load_dataset
from retriever import MedicalRetriever
from entity_recognizer import extract_entities, format_entities

# Load environment variables
load_dotenv()

# ── Initialize everything once at startup ─────────────────────────

print("🚀 Initializing Medical Chatbot...")

# Load dataset
qa_pairs = load_dataset()

# Build retrieval index
retriever = MedicalRetriever()
retriever.build_index(qa_pairs)

# Setup Groq client
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
GROQ_MODEL = "llama-3.3-70b-versatile"

# Conversation history for context
conversation_history = []

print("✅ Medical Chatbot ready!\n")


# ── Helper functions ───────────────────────────────────────────────

def add_to_history(role, content):
    """Add a message to conversation history"""
    conversation_history.append({
        "role": role,
        "content": content
    })


def get_recent_history(n=4):
    """Get last n messages for context"""
    return conversation_history[-n:]


def clear_conversation():
    """Reset conversation history"""
    conversation_history.clear()


# ── Groq AI fallback ───────────────────────────────────────────────

def ask_groq(user_question, entities):
    """
    Use Groq AI when dataset has no good match.
    Includes entity context to make response more relevant.
    """

    # Build a context-aware system prompt
    system_prompt = """You are a helpful medical information assistant. 
You provide clear, accurate, evidence-based medical information.
Always remind users to consult a healthcare professional for personal medical advice.
Keep responses focused and concise."""

    # Add entity context to the user question if available
    entity_context = ""
    if entities["medical_terms"]:
        entity_context = f"\nDetected medical terms: {', '.join(entities['medical_terms'])}"
        entity_context += f"\nQuestion type: {entities['question_type']}"

    enhanced_question = user_question + entity_context

    # Build messages with recent history
    messages = [{"role": "system", "content": system_prompt}]
    messages += get_recent_history(4)
    messages.append({"role": "user", "content": enhanced_question})

    try:
        response = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            max_tokens=1024,
            temperature=0.3    # low temperature = more factual for medical info
        )
        return response.choices[0].message.content

    except Exception as e:
        return f"Sorry, I encountered an error: {str(e)}"


# ── Response builder ───────────────────────────────────────────────

def build_response(user_question, retrieval_result, entities, used_ai):
    """
    Build a clean, well-structured response to show the user.
    """

    response_parts = []

    # Add entity summary if found
    entity_summary = format_entities(entities)
    if entity_summary:
        response_parts.append(f"**Detected:** {entity_summary}\n")

    # Add the main answer
    if used_ai:
        response_parts.append("**Answer (AI Generated):**")
        response_parts.append(retrieval_result)
    else:
        response_parts.append("**Answer (From MedQuAD Dataset):**")
        response_parts.append(retrieval_result["answer"])

        # Add source info
        response_parts.append(
            f"\n**Source:** {retrieval_result['source']} | "
            f"**Match Score:** {retrieval_result['score']} | "
            f"**Type:** {retrieval_result['qtype']}"
        )

        # Show the matched question for transparency
        response_parts.append(
            f"\n**Matched Question:** _{retrieval_result['question']}_"
        )

    # Always add medical disclaimer
    response_parts.append(
        "\n---\n⚕️ *This information is for educational purposes only. "
        "Please consult a healthcare professional for medical advice.*"
    )

    return "\n\n".join(response_parts)


# ── Main chat function ─────────────────────────────────────────────

def chat(user_question):
    """
    Main function called by the UI.
    Takes a question, returns a full formatted response.
    """

    # Step 1 — Basic input validation
    if not user_question or len(user_question.strip()) < 3:
        return {
            "response": "Please enter a valid question.",
            "entities": {},
            "source": "validation",
            "used_ai": False
        }

    user_question = user_question.strip()

    # Step 2 — Extract medical entities
    entities = extract_entities(user_question)

    # Step 3 — Check if question is medical
    if not entities["is_medical"]:
        return {
            "response": (
                "⚕️ I'm a medical chatbot and can only answer health-related questions.\n\n"
                "Try asking about diseases, symptoms, treatments, or medications."
            ),
            "entities": entities,
            "source": "filter",
            "used_ai": False
        }

    # Step 4 — Search dataset for relevant answer
    retrieval_result = retriever.get_best_answer(
        user_question,
        threshold=0.2
    )

    # Step 5 — Use dataset answer or fall back to AI
    if retrieval_result:
        used_ai = False
        response_text = build_response(
            user_question,
            retrieval_result,
            entities,
            used_ai=False
        )
    else:
        used_ai = True
        ai_answer = ask_groq(user_question, entities)
        response_text = build_response(
            user_question,
            ai_answer,
            entities,
            used_ai=True
        )

    # Step 6 — Save to conversation history
    add_to_history("user", user_question)
    add_to_history("assistant", response_text)

    return {
        "response": response_text,
        "entities": entities,
        "source": "dataset" if not used_ai else "ai",
        "used_ai": used_ai
    }


# ── Test directly ──────────────────────────────────────────────────

if __name__ == "__main__":
    test_questions = [
        "What are the symptoms of diabetes?",
        "How is high blood pressure treated?",
        "What causes asthma attacks?",
        "What is the weather today?",   # non-medical test
        "tell me about cancer treatment options"
    ]

    for question in test_questions:
        print(f"\n{'='*60}")
        print(f"Q: {question}")
        print(f"{'='*60}")
        result = chat(question)
        print(result["response"])
        print(f"\n[Source: {result['source']}]")