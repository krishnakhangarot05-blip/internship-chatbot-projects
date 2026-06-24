# context_manager.py

class ConversationContext:
    def __init__(self):
        self.current_language = "en"
        self.language_history = []
        self.message_history = []
        self.switch_count = 0
        self.last_sentiment = "neutral"

    def update(self, user_message: str, detected_language: str,
               english_translation: str, sentiment: str, bot_response: str):

        # Detect language switch
        if detected_language != "mixed":
            if detected_language != self.current_language:
                self.switch_count += 1
                self.current_language = detected_language

        # Save language to history
        self.language_history.append(detected_language)

        # Save last sentiment
        self.last_sentiment = sentiment

        # Save message to history (keep last 5 only)
        self.message_history.append({
            "user": user_message,
            "english": english_translation,
            "language": detected_language,
            "sentiment": sentiment,
            "bot": bot_response
        })

        if len(self.message_history) > 5:
            self.message_history.pop(0)

    def get_context_summary(self) -> str:
        if not self.message_history:
            return "No previous context."

        summary = "Previous conversation context:\n"
        for i, turn in enumerate(self.message_history[-3:], 1):
            summary += f"Turn {i} [{turn['language']}]: User: {turn['english']} | Bot: {turn['bot']}\n"
        return summary

    def get_reply_language(self, detected_language: str) -> str:
        # For mixed language, reply in the last known single language
        if detected_language == "mixed":
            for lang in reversed(self.language_history):
                if lang != "mixed":
                    return lang
            return "en"
        return detected_language

    def get_status(self) -> dict:
        return {
            "current_language": self.current_language,
            "switch_count": self.switch_count,
            "total_turns": len(self.message_history),
            "language_history": self.language_history[-5:]
        }


# Global context store — one per session
session_contexts = {}

def get_context(session_id: str) -> ConversationContext:
    if session_id not in session_contexts:
        session_contexts[session_id] = ConversationContext()
    return session_contexts[session_id]

def clear_context(session_id: str):
    if session_id in session_contexts:
        del session_contexts[session_id]


# ---- TEST ----
if __name__ == "__main__":
    ctx = ConversationContext()

    # Simulate a multilingual conversation
    turns = [
        ("Where is my order?", "en", "Where is my order?", "neutral", "Your order will arrive in 5-7 days."),
        ("मेरा पैसा वापस कब मिलेगा?", "hi", "When will I get my refund?", "anxious", "आपका रिफंड 7-10 दिनों में मिलेगा।"),
        ("Où est mon colis?", "fr", "Where is my package?", "neutral", "Votre colis arrivera dans 5-7 jours."),
        ("My order है late, c'est ridiculous!", "mixed", "My order is late, it's ridiculous!", "frustrated", "Je suis désolé pour le retard."),
    ]

    print("=== CONTEXT TRACKING TEST ===\n")
    for user_msg, lang, english, sentiment, bot in turns:
        ctx.update(user_msg, lang, english, sentiment, bot)
        status = ctx.get_status()
        reply_lang = ctx.get_reply_language(lang)
        print(f"User [{lang}]: {user_msg}")
        print(f"Reply in:    {reply_lang}")
        print(f"Switches:    {status['switch_count']}")
        print(f"History:     {status['language_history']}")
        print()

    print("=== CONTEXT SUMMARY ===")
    print(ctx.get_context_summary())