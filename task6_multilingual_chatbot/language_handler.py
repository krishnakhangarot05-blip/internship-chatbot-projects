# language_handler.py
import os
import json
from groq import Groq
from dotenv import load_dotenv
from langdetect import detect, LangDetectException

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Supported languages
SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "ja": "Japanese",
    "fr": "French"
}

LANGUAGE_DETECT_PROMPT = """
You are a language detection and translation engine.
Analyze the given message and return ONLY a JSON object with no extra text:

{
    "detected_language": one of ["en", "hi", "ja", "fr", "mixed"],
    "primary_language": one of ["en", "hi", "ja", "fr"],
    "translated_to_english": "the message translated to English",
    "is_mixed": true or false,
    "languages_found": list of language codes found in message
}

Rules:
- mixed = message contains words from more than one language
- primary_language = the dominant language in the message
- always provide translated_to_english even if already in English
- supported languages: en=English, hi=Hindi, ja=Japanese, fr=French
"""

def detect_and_translate(user_message: str) -> dict:
    # First use langdetect for quick detection
    try:
        quick_detect = detect(user_message)
    except LangDetectException:
        quick_detect = "en"

    # Then use LLM for accurate detection + translation
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": LANGUAGE_DETECT_PROMPT},
            {"role": "user", "content": user_message}
        ],
        temperature=0.1
    )

    raw = response.choices[0].message.content.strip()

    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        result = {
            "detected_language": quick_detect,
            "primary_language": quick_detect,
            "translated_to_english": user_message,
            "is_mixed": False,
            "languages_found": [quick_detect]
        }

    return result


TRANSLATION_PROMPT = """
You are a professional translator.
Translate the given English text to {target_language}.

Rules:
- Translate naturally, not word by word
- Keep the same tone (urgent, warm, calm, professional)
- Keep any order numbers, amounts, or dates as-is
- Return ONLY the translated text, nothing else
"""

def translate_response(english_text: str, target_language_code: str) -> str:
    # No translation needed for English
    if target_language_code == "en":
        return english_text

    target_language = SUPPORTED_LANGUAGES.get(target_language_code, "English")

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": TRANSLATION_PROMPT.format(target_language=target_language)
            },
            {"role": "user", "content": english_text}
        ],
        temperature=0.3
    )

    return response.choices[0].message.content.strip()


# ---- TEST ----
if __name__ == "__main__":
    test_messages = [
        "Where is my order?",
        "मेरा ऑर्डर कहाँ है?",
        "Où est ma commande?",
        "私の注文はどこですか？",
        "My order है late, c'est ridiculous!"
    ]

    print("=== DETECTION TEST ===\n")
    for msg in test_messages:
        result = detect_and_translate(msg)
        print(f"Message:     {msg}")
        print(f"Detected:    {result['detected_language']}")
        print(f"Mixed:       {result['is_mixed']}")
        print(f"In English:  {result['translated_to_english']}")
        print()

    print("=== TRANSLATION TEST ===\n")
    english = "Your order will be delivered within 5-7 business days."
    for code in ["hi", "ja", "fr"]:
        translated = translate_response(english, code)
        print(f"{SUPPORTED_LANGUAGES[code]}: {translated}")