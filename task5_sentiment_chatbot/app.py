# app.py
from flask import Flask, request, jsonify, render_template, session
from sentiment import analyze_sentiment
from rag_pipeline import load_knowledge_base, generate_response
import os
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.secret_key = os.urandom(24)

# Load knowledge base when app starts
load_knowledge_base()

@app.route("/")
def index():
    # Initialize chat history in session
    session["chat_history"] = []
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_message = data.get("message", "").strip()

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    # Step 1 — detect sentiment
    sentiment_data = analyze_sentiment(user_message)

    # Step 2 — generate sentiment-aware response
    bot_response = generate_response(user_message, sentiment_data)

    # Step 3 — save to session history
    if "chat_history" not in session:
        session["chat_history"] = []

    session["chat_history"].append({
        "user": user_message,
        "bot": bot_response,
        "sentiment": sentiment_data["sentiment"],
        "tone": sentiment_data["suggested_tone"]
    })
    session.modified = True

    # Step 4 — return response with sentiment info
    return jsonify({
        "response": bot_response,
        "sentiment": sentiment_data["sentiment"],
        "confidence": sentiment_data["confidence"],
        "emotion_words": sentiment_data["emotion_words"],
        "suggested_tone": sentiment_data["suggested_tone"]
    })

@app.route("/history", methods=["GET"])
def history():
    return jsonify(session.get("chat_history", []))

@app.route("/clear", methods=["POST"])
def clear():
    session["chat_history"] = []
    return jsonify({"status": "cleared"})

if __name__ == "__main__":
    app.run(debug=True)