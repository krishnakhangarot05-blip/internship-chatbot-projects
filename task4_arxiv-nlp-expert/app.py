import streamlit as st
from rag_engine import ask_expert
from context_manager import ConversationManager

st.set_page_config(page_title="arXiv NLP Expert", page_icon="📚", layout="wide")

st.title("📚 arXiv NLP Expert")
st.caption("Ask questions about NLP & LLM research — answers grounded in real arXiv papers.")

# Streamlit reruns this whole script on every interaction, so anything that
# needs to survive between messages (the conversation object, chat log)
# must live in st.session_state instead of a normal variable.
if "convo" not in st.session_state:
    st.session_state.convo = ConversationManager()
if "display_history" not in st.session_state:
    st.session_state.display_history = []  # what we show on screen (includes papers)

with st.sidebar:
    st.header("Settings")
    n_results = st.slider("Papers to retrieve per question", 2, 10, 5)
    if st.button("🗑️ Clear conversation"):
        st.session_state.convo = ConversationManager()
        st.session_state.display_history = []
        st.rerun()

# Re-render everything said so far (Streamlit redraws the full page each turn)
for turn in st.session_state.display_history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn.get("papers"):
            with st.expander(f"📄 Sources ({len(turn['papers'])} papers)"):
                for p in turn["papers"]:
                    st.markdown(
                        f"**{p['title']}**  \n"
                        f"`arXiv:{p['id']}` · {p['update_date']} · {p['authors']}"
                    )

query = st.chat_input("Ask about an NLP/LLM concept or paper...")

if query:
    st.session_state.display_history.append({"role": "user", "content": query, "papers": None})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Searching papers & thinking..."):
            # Same call order as your __main__ test block, so behavior matches
            st.session_state.convo.add_user_message(query)
            answer, papers = ask_expert(
                query,
                n_results=n_results,
                chat_history=st.session_state.convo.get_history_for_prompt(),
            )
            st.session_state.convo.add_assistant_message(answer)

        st.markdown(answer)
        with st.expander(f"📄 Sources ({len(papers)} papers)"):
            for p in papers:
                st.markdown(
                    f"**{p['title']}**  \n"
                    f"`arXiv:{p['id']}` · {p['update_date']} · {p['authors']}"
                )

    st.session_state.display_history.append({"role": "assistant", "content": answer, "papers": papers})