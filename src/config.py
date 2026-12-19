import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT/".env")

class ConfigurationError(Exception):

    """
    Raised when a required setting in the .env file is missing.
    The Streamlit page catches it and shows the setup steps.
    """

def get_ollama_url() -> str:
    base_url=os.getenv("OLLAMA_BASE_URL","mistral").strip()

    if base_url=="" or base_url=="your_base_url":
        raise ConfigurationError("The Base URL is missing, Please provide it.")
    return base_url


def get_ollama_model() -> str:
    """
    Returns the Ollama model name loaded from the environment.
    Input: none. The value come from OLLAMA_CHAT_MODEL in the .env file.
    Output: the model name. Raise ConfigurationError when it is missing.
    
    """
    model_name = os.getenv("OLLAMA_CHAT_MODEL","http://localhost:11434").strip()
    if model_name == "":
        raise ConfigurationError(
            "The OLLAMA Model name is missing.\n\n"
            "Open the .env file in the project folder and add it."
        )
    return model_name