import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

import streamlit as st
from dotenv import load_dotenv
from rag_chain import build_chain

load_dotenv()

SAMPLE_QUESTIONS = [
    "Why is my mobile internet so slow?",
    "My calls keep dropping - what should I do?",
    "How do I activate international roaming?",
    "Why is my bill higher than usual this month?",
    "My phone shows SIM not detected after a restart",
    "How do I enable Wi-Fi calling?",
    "I was charged for roaming but had a bundle active",
    "How do I unlock my phone for another network?",
]

st.set_page_config(
    page_title="Telecom Support Chat",
    page_icon="phone",
    layout="centered",
)


@st.cache_resource
def get_chain(use_memory: bool):
    return build_chain(use_memory=use_memory)


if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

with st.sidebar:
    st.title("Telecom Support")
    st.caption("Powered by RAG and Qwen3-32B on Groq")
    st.divider()

    use_memory = st.toggle("Use conversation memory", value=True)
    st.caption("When off, each answer uses only the current question.")

    st.divider()
    st.markdown("**Sample questions**")
    st.caption("Click one to send it instantly.")
    for q in SAMPLE_QUESTIONS:
        if st.button(q, use_container_width=True):
            st.session_state.pending_question = q

    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []

st.title("Customer Care Assistant")
st.caption("Ask me anything about your mobile service: connectivity, billing, SIM, roaming, and more.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("Describe your issue...")
if st.session_state.pending_question:
    question = st.session_state.pending_question
    st.session_state.pending_question = None

if question:
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        chain = get_chain(use_memory)
        response = st.write_stream(chain.stream({"question": question, "history": history}))

    st.session_state.messages.append({"role": "assistant", "content": response})
