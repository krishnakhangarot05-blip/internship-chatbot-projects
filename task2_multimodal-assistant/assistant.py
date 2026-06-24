# assistant.py — Core AI logic for text and image understanding

import os
import base64
from groq import Groq
from dotenv import load_dotenv
from memory import get_last_n, add_message

# Load API key from .env file
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

MODEL = "meta-llama/llama-4-scout-17b-16e-instruct" # Groq model that supports text + image


def encode_image(image_path):
    """Convert image file to base64 string so we can send it to the AI"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def build_messages(user_text, image_path=None):
    """
    Build the message list to send to Groq.
    Includes conversation history + current user input.
    """

    # Start with a system message — tells AI how to behave
    system_message = {
        "role": "system",
        "content": (
            "You are a helpful multi-modal AI assistant. "
            "You can understand both text and images. "
            "If the user's question is unclear or ambiguous, ask for clarification. "
            "Always give evidence-based, thoughtful responses. "
            "If an image is provided, analyze it carefully before answering."
        )
    }

    # Get last 5 messages from memory for context
    history = get_last_n(5)

    # Build current user message
    if image_path:
        # If image is provided, send both text and image
        base64_image = encode_image(image_path)
        user_message = {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_image}"
                    }
                },
                {
                    "type": "text",
                    "text": user_text if user_text else "Please analyze this image."
                }
            ]
        }
    else:
        # Text only message
        user_message = {
            "role": "user",
            "content": user_text
        }

    # Combine: system + history + current message
    messages = [system_message] + history + [user_message]
    return messages


def get_response(user_text, image_path=None):
    """
    Main function — sends input to Groq and returns AI response.
    Also saves messages to memory.
    """

    try:
        # Build the full message list
        messages = build_messages(user_text, image_path)

        # Send to Groq API
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            max_tokens=1024,
            temperature=0.7   # 0 = very precise, 1 = more creative
        )

        # Extract the reply text
        reply = response.choices[0].message.content

        # Save both user message and AI reply to memory
        if image_path:
            add_message("user", f"[Image uploaded] {user_text}")
        else:
            add_message("user", user_text)

        add_message("assistant", reply)

        return reply

    except Exception as e:
        return f"Error communicating with AI: {str(e)}"