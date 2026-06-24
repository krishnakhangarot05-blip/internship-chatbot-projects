# retriever.py — Finds the most relevant answer from the dataset

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class MedicalRetriever:
    """
    Retrieves the most relevant QA pair for a given user question
    using TF-IDF and cosine similarity.
    """

    def __init__(self):
        self.qa_pairs = []          # stores all QA pairs
        self.vectorizer = None      # TF-IDF vectorizer
        self.question_vectors = None  # matrix of all question vectors

    def build_index(self, qa_pairs):
        """
        Convert all questions to TF-IDF vectors.
        Must be called once before searching.
        """
        self.qa_pairs = qa_pairs

        print("Building search index...")

        # Extract just the question texts
        questions = [pair["question"] for pair in qa_pairs]

        # Create and fit the TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=10000,    # only use top 10,000 words
            stop_words="english",  # ignore common words like "the", "is", "what"
            ngram_range=(1, 2)     # consider single words AND two-word phrases
        )

        # Convert all questions to vectors
        self.question_vectors = self.vectorizer.fit_transform(questions)

        print(f"✅ Search index built for {len(qa_pairs)} questions")

    def search(self, user_question, top_k=3, threshold=0.2):
        """
        Find the most relevant QA pairs for a user question.

        Args:
            user_question: the question the user typed
            top_k: how many results to return
            threshold: minimum similarity score (0 to 1)

        Returns:
            list of matching QA pairs with scores, or empty list
        """

        if self.vectorizer is None:
            return []

        # Convert user question to a vector
        user_vector = self.vectorizer.transform([user_question])

        # Calculate similarity between user question and ALL dataset questions
        similarities = cosine_similarity(user_vector, self.question_vectors)[0]

        # Get indices of top_k most similar questions
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = similarities[idx]

            # Only include results above the threshold
            if score < threshold:
                continue

            results.append({
                "question": self.qa_pairs[idx]["question"],
                "answer": self.qa_pairs[idx]["answer"],
                "source": self.qa_pairs[idx]["source"],
                "qtype": self.qa_pairs[idx]["qtype"],
                "score": round(float(score), 3)
            })

        return results

    def get_best_answer(self, user_question, threshold=0.2):
        """
        Returns the single best answer for a user question.
        Returns None if no good match found.
        """
        results = self.search(user_question, top_k=1, threshold=threshold)

        if results:
            return results[0]
        return None


# Test it directly
if __name__ == "__main__":
    from data_loader import load_dataset

    # Load dataset
    qa_pairs = load_dataset()

    # Build retriever
    retriever = MedicalRetriever()
    retriever.build_index(qa_pairs)

    # Test search
    test_questions = [
        "What are the symptoms of diabetes?",
        "How is cancer treated?",
        "What causes high blood pressure?"
    ]

    for question in test_questions:
        print(f"\n🔍 Question: {question}")
        result = retriever.get_best_answer(question)

        if result:
            print(f"✅ Match Score: {result['score']}")
            print(f"📋 Matched Q:  {result['question']}")
            print(f"💊 Answer:     {result['answer'][:200]}...")
        else:
            print("❌ No good match found")