import warnings
warnings.filterwarnings("ignore")

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage,AIMessage, BaseMessage

_session_histories : dict[str, InMemoryChatMessageHistory] = {}

def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if not session_id in _session_histories:
        _session_histories[session_id]= InMemoryChatMessageHistory()
    return _session_histories[session_id]

def get_messages(session_id: str) -> list[BaseMessage]:
    return list(get_session_history(session_id).messages)

def add_user_message(session_id: str, message:str) -> None:
    """
    Saves the customer's message in that session's history.
    Input: session_id, message, the text customer typed
    Output: none: The history gains one HumanMessage.
    Example: add_user_message("session_1", "I need a refund") stores that sentence.
    
    """
    humnan_message=HumanMessage(content=message)
    get_session_history(session_id=session_id).add_message(humnan_message)

def add_ai_message(session_id:str, message:str) -> None:
    """
    Saves thet chatbot reply in the session's history.
    Input: session_id, message, the reply text shown to customer.
    Output: none: The history gains one AIMessage.
    
    """
    ai_message=AIMessage(content=message)
    get_session_history(session_id=session_id).add_message(ai_message)


def clear_history(session_id:str) ->None:
    """
    Deletes every saved message for one streamlit session.
    Input: session_id for the chat that used start over.
    Output: none, The next get_message call return an empty list.
    
    """
    if session_id in _session_histories:
        _session_histories[session_id].clear()