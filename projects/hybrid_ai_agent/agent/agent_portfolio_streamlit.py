# agent_portfolio_streamlit.py

import streamlit as st
from agent_main_hybrid import ask_agent  # make sure this function takes a question string

# -----------------------
# Page setup
# -----------------------
st.set_page_config(
    page_title="Hybrid Agent Demo",
    page_icon="🤖",
    layout="wide"
)

# -----------------------
# Sidebar with instructions & example questions
# -----------------------
st.sidebar.title("Hybrid Agent Instructions")
st.sidebar.write("""
This agent can answer questions about:

- Churn 🛑
- Revenue 💰
- Customer Counts 👥
""")

# Example questions as buttons
st.sidebar.subheader("Try an example:")
example_questions = [
    "What was the churn last month?",
    "Revenue for January?",
    "How many active customers do we have?"
]

for q in example_questions:
    if st.sidebar.button(q):
        st.session_state.history.append(("You", q))
        response = ask_agent(q)
        st.session_state.history.append(("Agent", response))

# -----------------------
# Chat area title
# -----------------------
st.markdown("<h1 style='text-align: center;'>🤖 Hybrid Agent</h1>", unsafe_allow_html=True)
st.markdown("---")

# -----------------------
# Session state for conversation
# -----------------------
if "history" not in st.session_state:
    st.session_state.history = []

# -----------------------
# Input area
# -----------------------
question = st.text_input("Or type your own question:")

if question:
    response = ask_agent(question)

    # Handle exit keyword
    if response == "exit":
        st.warning("Session ended. Refresh to start again.")
    else:
        st.session_state.history.append(("You", question))
        st.session_state.history.append(("Agent", response))

# -----------------------
# Display conversation with chat bubbles
# -----------------------
for speaker, text in st.session_state.history:
    if speaker == "You":
        st.markdown(f"""
        <div style='background-color:#d1f0d1; padding:10px; border-radius:10px; margin:5px;'>
            <b>You:</b> {text}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style='background-color:#cce5ff; padding:10px; border-radius:10px; margin:5px;'>
            <b>Agent:</b> {text}
        </div>
        """, unsafe_allow_html=True)

# -----------------------
# Spacer to push content up
# -----------------------
st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)
