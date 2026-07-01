import streamlit as st

from rag.qa_engine import answer_question


st.set_page_config(page_title="GraphRAG Knowledge Discovery", page_icon="🕸️", layout="wide")

st.title("🕸️ GraphRAG Knowledge Discovery")
st.caption("Ask a question. Answers are grounded in a Neo4j knowledge graph + vector search over your documents.")

# -------- SIDEBAR SETTINGS --------
with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Vector passages to retrieve", min_value=1, max_value=10, value=5)
    st.markdown("---")
    st.markdown(
        "**How it works**\n\n"
        "1. Your question is matched against a Neo4j graph of extracted entities/relationships\n"
        "2. It's also matched against a FAISS vector index of raw document chunks\n"
        "3. Both contexts are combined and passed to the LLM to generate a grounded answer"
    )

# -------- SESSION STATE FOR CHAT HISTORY --------
if "history" not in st.session_state:
    st.session_state.history = []  # list of dicts: {question, answer, graph_context, vector_context}

# -------- QUESTION INPUT --------
question = st.chat_input("Ask a question about your documents...")

if question:
    with st.spinner("Querying graph + vector index..."):
        try:
            result = answer_question(question, top_k=top_k)
            st.session_state.history.append(result)
        except Exception as e:
            st.error(f"Something went wrong: {e}")

# -------- DISPLAY CONVERSATION (most recent first) --------
for entry in reversed(st.session_state.history):
    with st.chat_message("user"):
        st.write(entry["question"])

    with st.chat_message("assistant"):
        st.write(entry["answer"])

        with st.expander("Show sources"):
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Graph relations")
                st.text(entry["graph_context"])

            with col2:
                st.subheader("Matched passages")
                st.text(entry["vector_context"])

# -------- EMPTY STATE --------
if not st.session_state.history:
    st.info("No questions asked yet. Try something like: *What improves BERT?*")