# agent_main_hybrid.py

from langchain.agents import Tool, initialize_agent
from langchain_community.llms import FakeListLLM

# -----------------------
# 1. Define your tools
# -----------------------
tools = [
    Tool(
        name="Churn Tool",
        func=lambda q: "Churn is 12% last month.",
        description="Use this for questions about churn"
    ),
    Tool(
        name="Revenue Tool",
        func=lambda q: "Revenue last month was $120,000.",
        description="Use this for questions about revenue"
    ),
    Tool(
        name="Customer Count Tool",
        func=lambda q: "We have 5,432 active customers.",
        description="Use this for questions about customer counts"
    )
]

# Keywords for each tool
tool_keywords = {
    "Churn Tool": ["churn", "lost customers", "customer attrition", "churn rate"],
    "Revenue Tool": ["revenue", "income", "sales", "profit"],
    "Customer Count Tool": ["customers", "active users", "accounts", "user count"]
}

# -----------------------
# 2. Fake LLM placeholder
# -----------------------
fake_llm = FakeListLLM(responses=[])

# -----------------------
# 3. Initialize agent
# -----------------------
agent_instance = initialize_agent(tools, fake_llm, agent="zero-shot-react-description", verbose=False)

# -----------------------
# 4. Agent function
# -----------------------
def ask_agent(question: str) -> str:
    """
    Ask a question to the agent.
    Returns the agent's response, using keywords for tool selection.
    """
    question_lower = question.lower()
    response = None
    used_tool = None

    # Check for help
    if question_lower in ["help", "?"]:
        help_text = "I can answer questions about:\n"
        for tool in tools:
            help_text += f"- {tool.name}: {tool.description}\n"
        help_text += "Type 'exit' to quit.\n"
        return help_text

    # Check for exit
    if question_lower in ["exit", "quit"]:
        return "exit"

    # Check each tool's keywords
    for tool in tools:
        for keyword in tool_keywords[tool.name]:
            if keyword in question_lower:
                response = tool.run(question)
                used_tool = tool.name
                break
        if response:
            break

    # Fallback if no keywords matched
    if response is None:
        response = "Sorry, I don’t have the answer to that."

    # Return with tool info if applicable
    if used_tool:
        return f"(via {used_tool}): {response}"
    else:
        return response
