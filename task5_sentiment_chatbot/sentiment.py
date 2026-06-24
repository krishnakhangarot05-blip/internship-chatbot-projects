# sentiment.py
import json
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

SENTIMENT_PROMPT = """
You are a sentiment analysis engine for an e-commerce customer service chatbot.
Analyze the emotional tone of the customer's message.

Return ONLY a JSON object with this exact structure, no extra text, no markdown:
{
    "sentiment": one of ["positive", "negative", "neutral", "frustrated", "anxious"],
    "confidence": a float between 0.0 and 1.0,
    "emotion_words": list of words in the message that indicate emotion,
    "suggested_tone": one of ["warm", "empathetic", "urgent", "calm", "professional"]
}

Tone rules:
- frustrated -> urgent (act fast, apologize immediately)
- anxious -> calm (reassure, be gentle)
- negative -> empathetic (acknowledge pain, offer help)
- positive -> warm (match their energy, be friendly)
- neutral -> professional (clear and informative)

Critical distinction rules:
- frustrated = customer is ANGRY, using words like ridiculous, unacceptable, worst, horrible, still waiting, demand
- negative = customer is SAD or DISAPPOINTED, using words like disappointed, upset, sad, expected better
- If the message contains complaints about delays + strong angry words = frustrated
- If the message contains sadness or letdown = negative
"""

def analyze_sentiment(user_message: str) -> dict:
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SENTIMENT_PROMPT},
            {"role": "user", "content": user_message}
        ],
        temperature=0.1
    )

    raw = response.choices[0].message.content.strip()

    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        result = {
            "sentiment": "neutral",
            "confidence": 0.5,
            "emotion_words": [],
            "suggested_tone": "professional"
        }

    return result


# ---- TEST ----
if __name__ == "__main__":
    tests = [
        "My order is 10 days late, this is ridiculous!",
        "Thank you so much, the product is amazing!",
        "What is your return policy?",
        "I am worried my payment went through but I got no confirmation.",
        "I am really disappointed, the product arrived damaged."
    ]
    for msg in tests:
        print(f"\n Message: {msg}")
        print(f" Result: {analyze_sentiment(msg)}")