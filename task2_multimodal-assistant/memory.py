# memory.py — Manages conversation history

conversation_history = []  # This list stores all messages

def add_message(role, content):
    """Add a new message to history"""
    conversation_history.append({
        "role": role,      # either "user" or "assistant"
        "content": content
    })

def get_history():
    """Return the full conversation history"""
    return conversation_history

def clear_history():
    """Reset/clear the conversation"""
    conversation_history.clear()

def get_last_n(n=5):
    """Return only the last N messages (to avoid sending too much to AI)"""
    return conversation_history[-n:]