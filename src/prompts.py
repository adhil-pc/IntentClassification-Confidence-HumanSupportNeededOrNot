from langchain_core.prompts import (ChatPromptTemplate,HumanMessagePromptTemplate
                                    ,MessagesPlaceholder, SystemMessagePromptTemplate)

SYSTEM_PROMPT = """

You are a polite and helpful customer support representative.

Answer the customer's latest question clearly and concisely. Use earlier messages
to understand what the customer has already told you. Only state buiusness rules that the
customer has already provided. When a policy, price, refund rule, or account detail is unkown,
say that you dont know and recommend contacting human support.

Choose exactly one intent for the latest customer message:
Billing, Refund, Technical support, General Inquiry , or Other

set requires_human_support to true when the customer should talk to a person.

Set confidence to a number from 0 to 1.

{format_instructions}

""".strip()

def create_chat_prompt() -> ChatPromptTemplate:
    """
    Builds the chat prompt template used for every customer message.
    Input: none, Callers later provide history, user_message, and format_instructions.
    Output: a ChatPromptTemplate that becomes a SystemMessage, past messages and a HumanMessage.
    
    """
    # SystemMessagePromptTemplate becomes a SystemMessage when the prompt is filles in
    # That SysyemMessage holds the assistand instructions.
    system_message_prompt =  SystemMessagePromptTemplate.from_template(SYSTEM_PROMPT)

    # HumanMessagePromptTemplate becomes a human message
    # That Human Message holds the cusotmers latest question.
    human_message_prompt = HumanMessagePromptTemplate.from_template("{user_message}")


    #MessagesPlaceholder inserts the Saved HumanMessages and AIMessage objects
    #between the instructions and the new question.
    return ChatPromptTemplate([
        system_message_prompt,
        MessagesPlaceholder(variable_name="history"),#it injects an existing list of messages into a prompt template at runtime.
        human_message_prompt
    ])