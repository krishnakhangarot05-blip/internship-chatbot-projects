# validator.py — Validates user input and AI responses

# Words that suggest the user is being vague
AMBIGUOUS_KEYWORDS = [
    "it", "this", "that", "them", "they",
    "explain", "tell me", "what about", "how about"
]

# Phrases that suggest the AI gave a weak/unhelpful response
WEAK_RESPONSE_PHRASES = [
    "i don't know",
    "i am not sure",
    "i cannot",
    "i can't",
    "no information",
    "not available",
    "unclear",
    "i don't have"
]


def is_ambiguous(user_text):
    """
    Check if user input is too vague.
    Returns True if the message is likely ambiguous.
    """

    if not user_text or len(user_text.strip()) == 0:
        return True  # Empty input

    words = user_text.lower().strip().split()

    # If message is very short (1-2 words), likely vague
    if len(words) <= 2:
        return True

    # If message contains ambiguous keywords but no clear subject
    ambiguous_count = sum(1 for word in words if word in AMBIGUOUS_KEYWORDS)
    if ambiguous_count > 0 and len(words) < 5:
        return True

    return False


def is_weak_response(response_text):
    """
    Check if AI response is unhelpful or too short.
    Returns True if response seems weak.
    """

    if not response_text or len(response_text.strip()) < 20:
        return True  # Too short

    response_lower = response_text.lower()

    # Check if response contains weak phrases
    for phrase in WEAK_RESPONSE_PHRASES:
        if phrase in response_lower:
            return True

    return False


def validate_input(user_text, image_path=None):
    """
    Validate user input before sending to AI.
    Returns (is_valid, message)
    """

    # If image is uploaded with no text, that's totally fine
    if image_path and (not user_text or len(user_text.strip()) == 0):
        return True, None

    # If no image and no text at all
    if not image_path and (not user_text or len(user_text.strip()) == 0):
        return False, "Please type a message or upload an image."

    # Check for ambiguous text (only if no image provided)
    if not image_path and is_ambiguous(user_text):
        return False, "Your message seems unclear. Could you please provide more detail or context?"

    return True, None


def validate_response(response_text):
    """
    Validate AI response before showing to user.
    Returns (is_valid, message)
    """

    if is_weak_response(response_text):
        return False, "I wasn't able to generate a helpful response. Could you rephrase your question or provide more context?"

    return True, response_text