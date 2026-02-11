from agent.agent_main_hybrid import initialize_agent, tools, fake_llm

# Initialize your hybrid agent once
agent = initialize_agent(tools, fake_llm, agent="zero-shot-react-description", verbose=False)

def ask_agent(question: str) -> str:
    """
    Ask the hybrid agent a question and get a response.
    No terminal input required.
    """
    try:
        response = agent.run(question)
        return response
    except Exception as e:
        return f"Sorry, I couldn't answer that. ({e})"
