"""
llm.py - one place for the Claude client, model name, and response parsing
"""

import anthropic
from dotenv import load_dotenv

# reads ANTHROPIC_API_KEY from .env
load_dotenv()

MODEL = "claude-sonnet-5-6"

client = anthropic.Anthropic()


def ask_claude(user: str, system: str = "", max_tokens: int = 4096) -> str:
    """
    send one message and return only the text of the reply

    Newer Claude models can return thinking blocks before the text, so pick
    blocks by type instead of assuming content[0] is the answer.
    max_tokens covers thinking + text, so it needs headroom even for short replies.
    """
    kwargs = {"system": system} if system else {}
    response = client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": user}],
        **kwargs,
    )
    return "".join(b.text for b in response.content if b.type == "text").strip()
