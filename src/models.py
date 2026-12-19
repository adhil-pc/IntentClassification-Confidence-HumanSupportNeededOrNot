from langchain_ollama import ChatOllama

from src.config import get_ollama_model,get_ollama_url

def create_chat_model() -> ChatOllama:
    """
    Creates the Ollama Chat model from the values in the .env file.
    Input: None. The API key and model name come from the config module.
    Output: A ChatOllama object that can generate customer-support replies.
    """

    #The key and model name are read from the environment
    #They are not writen in this file
    #temperature =0.3 keeps support replies steady.

    return ChatOllama(
        model=get_ollama_model(),
        base_url=get_ollama_url(),
        temperature=0.3
    )