# app.py
import os
from flask import Flask, request, jsonify, render_template
from groq import Groq
from apscheduler.schedulers.background import BackgroundScheduler
from updater import update_knowledge_base, query_knowledge_base

# ── Configure Groq ──────────────────────────────────────────
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

app = Flask(__name__)

# ── Start scheduler ─────────────────────────────────────────
scheduler = BackgroundScheduler()
scheduler.add_job(
    func=update_knowledge_base,
    trigger="interval",
    hours=6,
    id="knowledge_update"
)
scheduler.start()
print("✅ Scheduler started — knowledge base will update every 6 hours")

print("Running initial knowledge base update...")
update_knowledge_base()

# ── Route: Home page ────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

# ── Route: Chat ─────────────────────────────────────────────
@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_message = data.get("message", "").strip()

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    # Step 1: Search ChromaDB for relevant chunks
    relevant_chunks = query_knowledge_base(user_message, top_k=3)

    # Step 2: Build prompt with context
    if relevant_chunks:
        context = "\n\n".join(relevant_chunks)
        system_prompt = f"""You are a helpful assistant with access to a knowledge base.
Use the following retrieved context to answer the user's question.
If the context does not contain the answer, say so honestly.

Context:
{context}"""
    else:
        system_prompt = "You are a helpful assistant. Answer the user's question as best you can."

    # Step 3: Call Groq API
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ]
    )
    answer = response.choices[0].message.content
    return jsonify({"response": answer})

# ── Route: Manual update ────────────────────────────────────
@app.route("/update", methods=["POST"])
def manual_update():
    update_knowledge_base()
    return jsonify({"status": "Knowledge base updated successfully!"})

# ── Run the app ─────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True)