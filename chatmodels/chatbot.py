import streamlit as st
from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Load Environment Variables
load_dotenv()

# Initialize Model
model = ChatMistralAI(model="mistral-small-2603")

# Page Config
st.set_page_config(
    page_title="Funny AI Chatbot",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.chat-title{
    text-align:center;
    font-size:40px;
    font-weight:bold;
    color:#4F46E5;
}
.chat-subtitle{
    text-align:center;
    color:gray;
    margin-bottom:20px;
}
.user-msg{
    background:#2563EB;
    color:white;
    padding:12px;
    border-radius:15px;
    margin:10px 0;
}
.bot-msg{
    background:#F3F4F6;
    color:black;
    padding:12px;
    border-radius:15px;
    margin:10px 0;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="chat-title">🤖 Funny AI Chatbot</div>',
            unsafe_allow_html=True)

st.markdown('<div class="chat-subtitle">Powered by LangChain + Mistral AI</div>',
            unsafe_allow_html=True)

# Session State Initialization
if "messages" not in st.session_state:
    st.session_state.messages = [
        SystemMessage(content="You are Funny AI agent")
    ]

if "chat_display" not in st.session_state:
    st.session_state.chat_display = []

# Sidebar
with st.sidebar:
    st.header("Settings")

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = [
            SystemMessage(content="You are Funny AI agent")
        ]
        st.session_state.chat_display = []
        st.rerun()

# Display Chat History
for role, content in st.session_state.chat_display:
    if role == "user":
        st.markdown(
            f'<div class="user-msg">🧑 {content}</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            f'<div class="bot-msg">🤖 {content}</div>',
            unsafe_allow_html=True
        )

# Chat Input
prompt = st.chat_input("Type your message...")

if prompt:

    # User Message
    st.session_state.messages.append(
        HumanMessage(content=prompt)
    )
    st.session_state.chat_display.append(
        ("user", prompt)
    )

    # AI Response
    response = model.invoke(st.session_state.messages)

    st.session_state.messages.append(
        AIMessage(content=response.content)
    )

    st.session_state.chat_display.append(
        ("assistant", response.content)
    )

    st.rerun()