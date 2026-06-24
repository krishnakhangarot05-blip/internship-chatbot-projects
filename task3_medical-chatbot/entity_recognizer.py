# entity_recognizer.py — Detects medical entities in user questions

import spacy

# Load spaCy English model
nlp = spacy.load("en_core_web_sm")

# ── Medical keyword lists ──────────────────────────────────────────

DISEASE_KEYWORDS = [
    "diabetes", "cancer", "asthma", "hypertension", "arthritis",
    "alzheimer", "parkinson", "epilepsy", "obesity", "depression",
    "anxiety", "schizophrenia", "autism", "hiv", "aids", "tuberculosis",
    "pneumonia", "bronchitis", "hepatitis", "cirrhosis", "leukemia",
    "lymphoma", "melanoma", "psoriasis", "eczema", "lupus", "fibromyalgia",
    "osteoporosis", "glaucoma", "cataracts", "anemia", "hemophilia",
    "stroke", "heart disease", "kidney disease", "liver disease",
    "high blood pressure", "low blood pressure", "blood pressure",
    "heart attack", "heart failure", "coronary", "thyroid"
]

SYMPTOM_KEYWORDS = [
    "pain", "fever", "headache", "nausea", "vomiting", "fatigue",
    "dizziness", "shortness of breath", "chest pain", "back pain",
    "joint pain", "muscle pain", "weakness", "numbness", "tingling",
    "swelling", "inflammation", "rash", "itching", "bleeding",
    "cough", "sneezing", "runny nose", "sore throat", "difficulty breathing",
    "insomnia", "loss of appetite", "weight loss", "weight gain",
    "blurred vision", "hearing loss", "memory loss", "confusion",
    "anxiety", "depression", "mood swings", "irritability",
    "frequent urination", "excessive thirst", "dry mouth"
]

TREATMENT_KEYWORDS = [
    "surgery", "medication", "therapy", "treatment", "chemotherapy",
    "radiation", "immunotherapy", "transplant", "vaccine", "antibiotic",
    "insulin", "dialysis", "physiotherapy", "rehabilitation",
    "diet", "exercise", "lifestyle", "supplement", "vitamin",
    "painkiller", "antidepressant", "antiviral", "antifungal",
    "steroid", "hormone", "blood transfusion", "oxygen therapy",
    "laser", "ultrasound", "biopsy", "screening", "monitoring"
]

QUESTION_TYPES = {
    "symptoms":   ["symptom", "symptoms", "sign", "signs", "feel", "feeling", "experience"],
    "treatment":  ["treat", "treatment", "cure", "therapy", "manage", "help", "relief"],
    "cause":      ["cause", "causes", "why", "reason", "trigger", "risk"],
    "diagnosis":  ["diagnose", "diagnosis", "test", "detect", "check", "identify"],
    "prevention": ["prevent", "prevention", "avoid", "reduce risk", "protect"],
    "definition": ["what is", "what are", "define", "definition", "explain", "describe"]
}


# ── Helper functions ───────────────────────────────────────────────

def find_matches(text, keyword_list):
    """
    Check which keywords from a list appear in the text.
    Returns a list of matched keywords.
    """
    text_lower = text.lower()
    matches = []

    for keyword in keyword_list:
        if keyword in text_lower:
            matches.append(keyword)

    return matches


def detect_question_type(text):
    """
    Detect what TYPE of question the user is asking.
    e.g. symptoms, treatment, cause, diagnosis
    """
    text_lower = text.lower()

    for qtype, keywords in QUESTION_TYPES.items():
        for keyword in keywords:
            if keyword in text_lower:
                return qtype

    return "general"


def extract_entities(user_question):
    """
    Main function — extracts all medical entities from a question.

    Returns a dictionary with:
    - diseases: list of disease/condition mentions
    - symptoms: list of symptom mentions
    - treatments: list of treatment mentions
    - question_type: what kind of question it is
    - medical_terms: all unique medical terms found
    - is_medical: whether the question seems medical at all
    """

    # Use spaCy to process the text
    doc = nlp(user_question)

    # Find matches in each category
    diseases   = find_matches(user_question, DISEASE_KEYWORDS)
    symptoms   = find_matches(user_question, SYMPTOM_KEYWORDS)
    treatments = find_matches(user_question, TREATMENT_KEYWORDS)

    # Detect question type
    question_type = detect_question_type(user_question)

    # Combine all found medical terms
    all_medical_terms = list(set(diseases + symptoms + treatments))

    # Extract named entities spaCy found (e.g. organizations, medical terms)
    spacy_entities = []
    for ent in doc.ents:
        if ent.label_ in ["ORG", "PRODUCT", "GPE", "PERSON", "NORP"]:
            continue   # skip non-medical entity types
        spacy_entities.append({
            "text": ent.text,
            "label": ent.label_
        })

    # Decide if the question is medical
    is_medical = (
        len(all_medical_terms) > 0 or
        question_type != "general" or
        any(word in user_question.lower() for word in [
            "medical", "health", "doctor", "hospital",
            "medicine", "drug", "disease", "patient"
        ])
    )

    return {
        "diseases":      diseases,
        "symptoms":      symptoms,
        "treatments":    treatments,
        "question_type": question_type,
        "medical_terms": all_medical_terms,
        "spacy_entities": spacy_entities,
        "is_medical":    is_medical
    }


def format_entities(entities):
    """
    Format extracted entities into a readable summary string.
    Used for displaying in the UI.
    """
    parts = []

    if entities["diseases"]:
        parts.append(f"🦠 Conditions: {', '.join(entities['diseases'])}")

    if entities["symptoms"]:
        parts.append(f"🤒 Symptoms: {', '.join(entities['symptoms'])}")

    if entities["treatments"]:
        parts.append(f"💊 Treatments: {', '.join(entities['treatments'])}")

    if entities["question_type"] != "general":
        parts.append(f"❓ Question type: {entities['question_type']}")

    if not parts:
        return None

    return " | ".join(parts)


# Test directly
if __name__ == "__main__":
    test_questions = [
        "What are the symptoms of diabetes?",
        "How is cancer treated with chemotherapy?",
        "What causes high blood pressure and headache?",
        "How to prevent heart disease?",
        "What is the weather today?"   # non-medical test
    ]

    for question in test_questions:
        print(f"\n🔍 Question: {question}")
        entities = extract_entities(question)
        formatted = format_entities(entities)

        print(f"   Is Medical:    {entities['is_medical']}")
        print(f"   Question Type: {entities['question_type']}")
        print(f"   Diseases:      {entities['diseases']}")
        print(f"   Symptoms:      {entities['symptoms']}")
        print(f"   Treatments:    {entities['treatments']}")
        print(f"   Summary:       {formatted}")