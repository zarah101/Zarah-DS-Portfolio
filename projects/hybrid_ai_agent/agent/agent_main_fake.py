# agent_main_fake.py

from agent.tools import preview_data, churn_summary, top_contract_churn
from langchain.agents import initialize_agent, Tool
from langchain.llms import FakeListLLM

# -----------------------------
# 1️⃣ Define tools
# -----------------------------
tools = [
    Tool(
        name="Preview Data",
        func=preview_data,
        description="See the first few rows of the dataset"
    ),
    Tool(
        name="Churn Summary",
        func=churn_summary,
        description="Get total churn counts"
    ),
    Tool(
        name="Top Contract Churn",
        func=top_contract_churn,
        description="See which contract types churn the most"
    ),
]

# -----------------------------
# 2️⃣ Initialize a Fake LLM
# -----------------------------
# Instead of static responses, we'll return the user's question
# This lets the agent "think" and call the correct tool dynamically
llm = FakeListLLM(responses=[
    "Let me check that for you...",
    "Working on it...",
    "Here’s what I found:"
])

# -----------------------------
# 3️⃣ Initialize agent
# -----------------------------
agent = initialize_agent(
    tools,
    llm,
    agent="zero-shot-react-description",
    verbose=True
)

# -----------------------------
# 4️⃣ Ask questions interactively
# -----------------------------
print("Dynamic Fake LLM Agent is running. Type 'exit' to quit.")
while True:
    question = input("\nEnter your question: ")
    if question.lower() in ["exit", "quit"]:
        print("Exiting agent.")
        break

    response = agent.run(question)
    print("Agent response:\n", response)
