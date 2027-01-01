"""Text helpers with no dependencies (used by the probe and the adapters)."""

from __future__ import annotations

from typing import Any


def message_text(message: Any) -> str:
    """Return the text of a LangChain message regardless of content format.

    Ollama and OpenAI-compatible models return ``content`` as a plain string.
    Gemini (via ``langchain-google-genai``) and Anthropic return a list of
    content blocks such as ``[{"type": "text", "text": ...}]``, sometimes with
    provider extras (thought signatures) attached. Adapters must not leak that
    structure into ``output``, or answer-presence grading would see ``"[{'type'..."``.
    """
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type", "text") == "text" and isinstance(block.get("text"), str):
                    parts.append(block["text"])
            else:
                text = getattr(block, "text", None)
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return "" if content is None else str(content)


#: Content blocks that are no part of an answer: the model's own reasoning.
_REASONING_BLOCKS = frozenset(("thinking", "redacted_thinking", "reasoning"))

#: Text in a form AgentProbe doesn't know, so whether it is empty isn't known either.
UNREAD_TEXT = "text AgentProbe can't read"

_OTHER_FIELDS = {
    "tool_calls": "a tool call",
    "invalid_tool_calls": "a tool call",
    "function_call": "a tool call",
    "refusal": "a refusal",
    "audio": "audio",
}


def _holds(value: Any) -> bool:
    """Whether a field holds something. A mock has every field, as a callable."""
    if value is None or callable(value):
        return False
    try:
        return bool(value)
    except Exception:  # noqa: BLE001 - e.g. a multi-element NumPy array
        return True


def other_content(message: Any) -> str | None:
    """What a message, or a streamed piece of one, holds besides text and reasoning, in
    words; None for nothing. The words are AgentProbe's own: a value from the message
    could be one that ``redact_keys`` masks."""

    def get(key: str) -> Any:
        return message.get(key) if isinstance(message, dict) else getattr(message, key, None)

    extra = get("additional_kwargs")  # where LangChain keeps a field it has no name for
    for key, what in _OTHER_FIELDS.items():
        values = (get(key), extra.get(key) if isinstance(extra, dict) else None)
        if any(_holds(value) for value in values):
            return what
    content = message if isinstance(message, list) else get("content")
    if not isinstance(content, list):
        known = content is None or isinstance(content, str) or callable(content)
        return None if known else UNREAD_TEXT
    for block in content:
        if isinstance(block, dict):
            kind, text = block.get("type", "text"), block.get("text")
        else:
            text = block if isinstance(block, str) else getattr(block, "text", None)
            kind = None if isinstance(block, str) else getattr(block, "type", None)
            # The OpenAI Responses API calls its text blocks "output_text".
            if isinstance(text, str) and (not isinstance(kind, str) or kind == "output_text"):
                kind = "text"
        if kind == "text":
            if not isinstance(text, str):
                return UNREAD_TEXT
        elif not (isinstance(kind, str) and kind in _REASONING_BLOCKS):
            return "other content, such as an image"
    return None


def exc_text(exc: BaseException) -> str:
    """``str(exc)``, or a placeholder when the exception's ``__str__`` raises.

    Only reports and records use this text; the exception object itself is untouched."""
    try:
        return str(exc)
    except Exception as err:  # noqa: BLE001 - __str__ of arbitrary user exceptions
        return f"<str() of {type(exc).__name__} raised {type(err).__name__}>"
