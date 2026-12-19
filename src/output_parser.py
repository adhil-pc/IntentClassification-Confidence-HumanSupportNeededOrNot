"""So output parses are mainly used to convert raw LLM text which can be messy, semi structured etc.. 
    into structured output such as JSON, pydantic etc..,
"""
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field, ValidationError

from typing import Literal

class SupportResponse(BaseModel):
    """
    The Structured result produced for one customer message.
    response is the text shown in the chat. intent is the question category

    """

    response : str = Field(description="The reply that should be displayed to the customer")
    intent : Literal[
        "Billing",
        "Refund",
        "Technical Support",
        "General Query",
        "Other"
    ] = Field(description="The category of the customer's latest message.")
    confidence : float = Field(
        ge=0, #Greater than equal 0
        le=1, #Less than equals 1
        description="How sure the category is, as number from 0 to 1."
    )
    requires_human_support : bool = Field(description="True when a human support agent should helps the customer.")


def create_output_parser() -> PydanticOutputParser:
    return PydanticOutputParser(pydantic_object=SupportResponse)

def parse_support_response(parser:PydanticOutputParser, model_text:str) ->SupportResponse:
    text = model_text.strip()

    # Some model replies wrap the JSON in a markdown fence: ```JSON...```
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[-1].startswith("```"):
            lines=lines[1:-1]
        else:
            lines=lines[1:]
        text = "\n".join(lines).strip()

    try:
        return parser.parse(text)
    except (OutputParserException, ValidationError, ValueError):
        return SupportResponse(
            response="I'm Sorry, I could not able to generate a complete answer. Please try again !!!",
            intent ="Other",
            confidence=0.0,
            requires_human_support=True,
        )