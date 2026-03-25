import os

from langchain_anthropic import ChatAnthropic
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

MINIMAX_BASE_URL = "https://api.minimax.io/v1"
MINIMAX_DEFAULT_MODEL = "MiniMax-M2.7"


def build_llm_via_langchain(provider: str, model: str):
    """Builds a language model via LangChain."""
    if provider == "openai":
        if "OPENAI_API_KEY" not in os.environ:
            raise ValueError("Please set the OPENAI_API_KEY environment variable.")
        return ChatOpenAI(model=model or "gpt-4")
    elif provider == "anthropic":
        if "ANTHROPIC_API_KEY" not in os.environ:
            raise ValueError("Please set the ANTHROPIC_API_KEY environment variable.")
        return ChatAnthropic(model=model or "claude-3-opus-20240229")
    elif provider == "minimax":
        if "MINIMAX_API_KEY" not in os.environ:
            raise ValueError("Please set the MINIMAX_API_KEY environment variable.")
        return ChatOpenAI(
            model=model or MINIMAX_DEFAULT_MODEL,
            api_key=os.environ["MINIMAX_API_KEY"],
            base_url=MINIMAX_BASE_URL,
        )
    elif provider == "ollama":
        return ChatOllama(model=model or "llama3.1")
    else:
        raise ValueError(f"Unrecognized LLM provider {provider}. Contributons are welcome!")
