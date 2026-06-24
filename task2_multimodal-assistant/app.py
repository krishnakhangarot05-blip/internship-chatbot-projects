# app.py — Main Flask server

import os
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from assistant import get_response
from validator import validate_input, validate_response
from memory import get_history, clear_history

app = Flask(__name__)

# Folder where uploaded images are temporarily saved
UPLOAD_FOLDER = "uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "webp"}
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


def allowed_file(filename):
    """Check if uploaded file is an allowed image type"""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    """Serve the main chat page"""
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    """
    Main chat endpoint.
    Receives text + optional image, returns AI response.
    """

    # Get text from the form
    user_text = request.form.get("message", "").strip()

    # Handle image upload if provided
    image_path = None
    if "image" in request.files:
        file = request.files["image"]
        if file and file.filename != "" and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            image_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(image_path)

    # Step 1 — Validate user input
    is_valid, validation_message = validate_input(user_text, image_path)
    if not is_valid:
        return jsonify({
            "response": validation_message,
            "status": "invalid_input"
        })

    # Step 2 — Get AI response
    ai_response = get_response(user_text, image_path)

    # Step 3 — Validate AI response
    is_good, final_response = validate_response(ai_response)

    # Step 4 — Clean up uploaded image after use
    if image_path and os.path.exists(image_path):
        os.remove(image_path)

    return jsonify({
        "response": final_response,
        "status": "success" if is_good else "weak_response"
    })


@app.route("/history", methods=["GET"])
def history():
    """Return full conversation history"""
    return jsonify({"history": get_history()})


@app.route("/clear", methods=["POST"])
def clear():
    """Clear conversation history"""
    clear_history()
    return jsonify({"message": "Conversation cleared successfully."})


if __name__ == "__main__":
    app.run(debug=True)