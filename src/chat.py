from langchain_core.messages import AIMessage

from src.memory import add_ai_message, add_user_message, get_messages
from src.models import create_chat_model
from src.output_parser import create_output_parser, parse_support_response, SupportResponse
from src.prompts import create_chat_prompt

def message_to_text(ai_message) -> str:
    if isinstance(ai_message, AIMessage):
        content=ai_message.content

    else:
        content=ai_message
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts= []
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, dict):
                text_parts.append(str(block.get("text","")))

        return "".join(text_parts)

    return str(content)

def get_chat_response(session_id: str, user_message:str, model=None) -> SupportResponse:
    """
    Answer one customer message with langchai workflow.
    Input: session_id, user_message , the text that customer typed.
    Output: a SupportResponse with the reply, intent, confidence, and human support flag.
    Example: "I want my money back" can return the intent "Refund"
    
    """

    #The streamlit app leaves the model empty, so the real ChatOllama model is created.
    if model is None:
        model=create_chat_model()

    prompt=create_chat_prompt()
    parser=create_output_parser()

    #Read the old message before saving the new question.
    #Saving the first would place the same question in the prompt twice.
    history=get_messages(session_id)

    #The | operator build the RunnableSequence
    #The prompt is filled first, then those messages are sent to the model.
    chain = prompt | model

    try:
        #These keys match the placeholders in the prompt template.
        ai_message = chain.invoke({
            "history":history,
            "format_instructions":parser.get_format_instructions(),
            "user_message":user_message,
            
        })
    except Exception:
        # Connection failured, a rejected URL, and etc show a short explanation only.
        # The raaw error can contain request details, so it stays off  the chat page.
        parsed = SupportResponse(
            response=(
                "I Could not reach the AI service. "
                "Check your internet connection and the OLLAMA_BASE_URL in your .env file, "
                "then try again !!!"
            ),
            intent="Other",
            confidence=0.0,
            requires_human_support=True,
        )
    else:
        # Runs only when the model call succeeded.
        parsed = parse_support_response(parser, message_to_text(ai_message))

    #Save the customer text and customer facing reply fro next run
    add_user_message(session_id, user_message)
    add_ai_message(session_id, parsed.response)

    return parsed
    



