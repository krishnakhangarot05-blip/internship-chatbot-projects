"""
Manages conversation history so the chatbot can handle follow-up
questions. Keeps messages in the {"role": ..., "content": ...} format
that Groq's chat API expects.
"""

MAX_TURNS_FOR_PROMPT = 6  # how many recent messages to feed back to the LLM


class ConversationManager:
    def __init__(self):
        self.history = []  # full log: list of {"role": "user"/"assistant", "content": str}

    def add_user_message(self, content):
        self.history.append({"role": "user", "content": content})

    def add_assistant_message(self, content):
        self.history.append({"role": "assistant", "content": content})

    def get_history_for_prompt(self):
        """Returns the most recent messages, trimmed so the prompt doesn't
        grow unbounded as the conversation gets long. Excludes the very
        latest user message since rag_engine.py adds that separately."""
        # All messages except the last one (the current question, which
        # ask_expert appends itself)
        prior = self.history[:-1] if self.history else []
        return prior[-MAX_TURNS_FOR_PROMPT:]

    def clear(self):
        self.history = []