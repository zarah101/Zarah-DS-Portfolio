from agent.agent_main_hybrid import initialize_agent, tools, fake_llm

# Initialize agent once
agent = initialize_agent(tools, fake_llm, agent="zero-shot-react-description", verbose=False)

def ask_agent(question: str) -> str:
    """
    Send a question to the hybrid agent and get a response.
    Handles errors gracefully.
    """
    try:
        response = agent.run(question)
        return response
    except Exception as e:
        return f"Sorry, I couldn't answer that. ({e})"
