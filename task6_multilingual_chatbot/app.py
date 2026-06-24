# app.py
from flask import Flask, request, jsonify, render_template, session
from sentiment import analyze_sentiment
from rag_pipeline import load_knowledge_base, generate_response
from language_handler import detect_and_translate, translate_response, SUPPORTED_LANGUAGES
from context_manager import get_context, clear_context
import os
import uuid
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.secret_key = os.urandom(24)

# Load knowledge base when app starts
load_knowledge_base()

@app.route("/")
def index():
    # Assign unique session ID
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_message = data.get("message", "").strip()

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    # Get session context
    session_id = session.get("session_id", "default")
    ctx = get_context(session_id)

    # Step 1 — detect language and translate to English
    lang_data = detect_and_translate(user_message)
    english_message = lang_data["translated_to_english"]
    detected_lang = lang_data["detected_language"]
    primary_lang = lang_data["primary_language"]

    # Step 2 — detect sentiment (always in English)
    sentiment_data = analyze_sentiment(english_message)

    # Step 3 — get conversation context summary
    conversation_context = ctx.get_context_summary()

    # Step 4 — generate English response with context
    english_response = generate_response(
        english_message,
        sentiment_data,
        conversation_context
    )

    # Step 5 — determine reply language
    reply_language = ctx.get_reply_language(detected_lang)

    # Step 6 — translate response to user's language
    final_response = translate_response(english_response, reply_language)

    # Step 7 — update context
    ctx.update(
        user_message,
        detected_lang,
        english_message,
        sentiment_data["sentiment"],
        english_response
    )

    # Step 8 — return everything to frontend
    return jsonify({
        "response": final_response,
        "english_response": english_response,
        "detected_language": detected_lang,
        "reply_language": reply_language,
        "language_name": SUPPORTED_LANGUAGES.get(reply_language, "English"),
        "sentiment": sentiment_data["sentiment"],
        "confidence": sentiment_data["confidence"],
        "emotion_words": sentiment_data["emotion_words"],
        "suggested_tone": sentiment_data["suggested_tone"],
        "context_status": ctx.get_status()
    })

@app.route("/clear", methods=["POST"])
def clear():
    session_id = session.get("session_id", "default")
    clear_context(session_id)
    session["session_id"] = str(uuid.uuid4())
    return jsonify({"status": "cleared"})

@app.route("/status", methods=["GET"])
def status():
    session_id = session.get("session_id", "default")
    ctx = get_context(session_id)
    return jsonify(ctx.get_status())

if __name__ == "__main__":
    app.run(debug=True)