"""Structured LLM calls with one corrective re-ask when the output fails validation."""

import logging

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel, ValidationError

from app.llm.router import routed
from app.logs import log

logger = logging.getLogger("llm")


async def call_structured[T: BaseModel](schema: type[T], messages: list[BaseMessage],
                                        provider: str | None) -> T:
    """Return a validated `schema` instance. On a parse/validation failure, re-ask once with the error."""
    llm = routed(provider, schema)
    try:
        result = await llm.ainvoke(messages)
        return result if isinstance(result, schema) else schema.model_validate(result)
    except (ValidationError, OutputParserException) as err:
        log(logger, "structured output invalid, re-asking", logging.WARNING,
            schema=schema.__name__, error=str(err)[:300])
        fix = HumanMessage(
            f"Your previous answer did not match the required {schema.__name__} schema: {str(err)[:500]}. "
            "Answer again, strictly following the schema."
        )
        result = await llm.ainvoke([*messages, fix])
        return result if isinstance(result, schema) else schema.model_validate(result)


def text_of(content: str | list) -> str:
    """Message content as text; some providers return a list of content blocks."""
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)


async def call_text(messages: list[BaseMessage], provider: str | None) -> str:
    """Plain-text call (used for the brief so it can stream token by token)."""
    msg = await routed(provider).ainvoke(messages)
    return text_of(msg.content).strip()
