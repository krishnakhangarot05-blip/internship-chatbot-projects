# app.py — Streamlit UI for Medical Q&A Chatbot

import streamlit as st
from chatbot import chat, clear_conversation

# ── Page configuration ─────────────────────────────────────────────
st.set_page_config(
    page_title="Medical Q&A Chatbot",
    page_icon="🏥",
    layout="wide"
)

# ── Custom CSS styling ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        color: white;
        margin-bottom: 1.5rem;
    }
    .entity-box {
        background: #f0f7ff;
        border-left: 4px solid #667eea;
        padding: 0.5rem 1rem;
        border-radius: 4px;
        font-size: 0.85rem;
        margin-bottom: 0.5rem;
    }
    .source-badge-dataset {
        background: #d4edda;
        color: #155724;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .source-badge-ai {
        background: #cce5ff;
        color: #004085;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .disclaimer {
        font-size: 0.8rem;
        color: #888;
        text-align: center;
        padding: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Session state setup ────────────────────────────────────────────

# Initialize chat history if it doesn't exist yet
if "messages" not in st.session_state:
    st.session_state.messages = []

if "total_questions" not in st.session_state:
    st.session_state.total_questions = 0

if "dataset_hits" not in st.session_state:
    st.session_state.dataset_hits = 0

if "ai_hits" not in st.session_state:
    st.session_state.ai_hits = 0


# ── Sidebar ────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://img.icons8.com/color/96/caduceus.png", width=80)
    st.title("🏥 Medical Q&A")
    st.markdown("---")

    # Stats
    st.subheader("📊 Session Stats")
    st.metric("Total Questions", st.session_state.total_questions)
    st.metric("Dataset Answers", st.session_state.dataset_hits)
    st.metric("AI Generated", st.session_state.ai_hits)

    st.markdown("---")

    # Clear chat button
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.total_questions = 0
        st.session_state.dataset_hits = 0
        st.session_state.ai_hits = 0
        clear_conversation()
        st.rerun()

    st.markdown("---")

    # Example questions
    st.subheader("💡 Example Questions")
    example_questions = [
        "What are symptoms of diabetes?",
        "How is high blood pressure treated?",
        "What causes asthma attacks?",
        "How to prevent heart disease?",
        "What are side effects of chemotherapy?"
    ]

    for example in example_questions:
        if st.button(example, use_container_width=True, key=example):
            st.session_state.pending_question = example
            st.rerun()

    st.markdown("---")
    st.markdown(
        "<div class='disclaimer'>⚕️ For educational purposes only.<br>"
        "Always consult a doctor.</div>",
        unsafe_allow_html=True
    )


# ── Main header ────────────────────────────────────────────────────

st.markdown("""
<div class='main-header'>
    <h1>🏥 Medical Q&A Chatbot</h1>
    <p>Powered by MedQuAD Dataset + Groq AI</p>
</div>
""", unsafe_allow_html=True)


# ── Display chat history ───────────────────────────────────────────

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        # Show entity info if available (for user messages)
        if message["role"] == "user":
            st.write(message["content"])

        # Show full response for assistant messages
        else:
            # Show source badge
            source = message.get("source", "")
            if source == "dataset":
                st.markdown(
                    "<span class='source-badge-dataset'>📚 From Dataset</span>",
                    unsafe_allow_html=True
                )
            elif source == "ai":
                st.markdown(
                    "<span class='source-badge-ai'>🤖 AI Generated</span>",
                    unsafe_allow_html=True
                )

            # Show entity box if entities were found
            entity_display = message.get("entity_display", "")
            if entity_display:
                st.markdown(
                    f"<div class='entity-box'>{entity_display}</div>",
                    unsafe_allow_html=True
                )

            # Show main response
            st.markdown(message["content"])


# ── Handle example question clicks ────────────────────────────────

if "pending_question" in st.session_state:
    pending = st.session_state.pending_question
    del st.session_state.pending_question

    # Add to chat history
    st.session_state.messages.append({
        "role": "user",
        "content": pending
    })

    # Get response
    with st.spinner("🔍 Searching medical database..."):
        result = chat(pending)

    # Update stats
    st.session_state.total_questions += 1
    if result["source"] == "dataset":
        st.session_state.dataset_hits += 1
    else:
        st.session_state.ai_hits += 1

    # Build entity display
    entities = result.get("entities", {})
    entity_parts = []
    if entities.get("diseases"):
        entity_parts.append(f"🦠 {', '.join(entities['diseases'])}")
    if entities.get("symptoms"):
        entity_parts.append(f"🤒 {', '.join(entities['symptoms'])}")
    if entities.get("treatments"):
        entity_parts.append(f"💊 {', '.join(entities['treatments'])}")
    entity_display = " &nbsp;|&nbsp; ".join(entity_parts)

    # Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["response"],
        "source": result["source"],
        "entity_display": entity_display
    })

    st.rerun()


# ── Chat input ─────────────────────────────────────────────────────

user_question = st.chat_input("Ask a medical question...")

if user_question:

    # Add user message to history
    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    # Show thinking spinner while getting response
    with st.spinner("🔍 Searching medical database..."):
        result = chat(user_question)

    # Update stats
    st.session_state.total_questions += 1
    if result["source"] == "dataset":
        st.session_state.dataset_hits += 1
    else:
        st.session_state.ai_hits += 1

    # Build entity display string
    entities = result.get("entities", {})
    entity_parts = []
    if entities.get("diseases"):
        entity_parts.append(f"🦠 {', '.join(entities['diseases'])}")
    if entities.get("symptoms"):
        entity_parts.append(f"🤒 {', '.join(entities['symptoms'])}")
    if entities.get("treatments"):
        entity_parts.append(f"💊 {', '.join(entities['treatments'])}")
    entity_display = " &nbsp;|&nbsp; ".join(entity_parts)

    # Save assistant response to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["response"],
        "source": result["source"],
        "entity_display": entity_display
    })

    st.rerun()