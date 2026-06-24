# AI/ML Internship — Chatbot Project Series 🤖

Six chatbots built during my AI/ML internship, each exploring a different facet of LLM-powered conversational AI — from self-updating knowledge bases to multilingual reasoning.

## Projects

| # | Project | What it does |

| 1 | [Self-Updating RAG Chatbot](./Task1/rag_chatbot) | Automatically refreshes its knowledge base from external sources, no manual retraining needed |
| 2 | [Multi-Modal AI Assistant](./task2_multimodal-assistant) | Reasons over text + images with conversational memory and response validation |
| 3 | [Medical Q&A Chatbot](./task3_medical-chatbot) | Answers medical questions using the MedQuAD dataset, with symptom/disease entity recognition |
| 4 | [arXiv NLP Domain-Expert Chatbot](./task4_arxiv-nlp-expert) | Answers advanced NLP questions grounded in real arXiv papers, handles follow-ups |
| 5 | [Sentiment-Aware E-Commerce Chatbot](./task5_sentiment_chatbot) | Detects customer sentiment and adapts its tone in real time |
| 6 | [Multilingual Chatbot](./task6_multilingual_chatbot) | Handles conversations across multiple languages while keeping context intact |

## Tech Stack

Groq API (`llama-3.3-70b-versatile`) · ChromaDB · sentence-transformers · spaCy · Flask / Streamlit · Python (Anaconda `dsml` env)

## Setup

```bash
conda activate dsml
cd <project-folder>
pip install -r requirements.txt
```

Each project needs its own `.env` file with:



Raw datasets are excluded from this repo (too large) — see each subfolder for download/setup steps.

## Run

```bash
python app.py            # Flask projects
streamlit run app.py     # Streamlit projects
```

## Author

**Krishna** — B.Tech CS (Data Science & ML), Laxmi Devi Institute of Engineering and Technology
AI/ML Internship Project Series, 2026
