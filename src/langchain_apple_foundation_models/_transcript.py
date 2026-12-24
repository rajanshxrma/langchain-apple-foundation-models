"""Translate LangChain message lists into Apple's Transcript format."""

from __future__ import annotations

import json
import uuid
from typing import Any, Optional, Sequence

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    ChatMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

# Blocks that repeat what `tool_calls` already carries, or that are private to another provider.
_IGNORED_BLOCKS = {"tool_use", "tool_call", "tool_call_chunk", "function_call", "thinking", "reasoning"}


def split_prompt(messages: Sequence[BaseMessage]) -> tuple[list[BaseMessage], str]:
    """Separate the final user turn (the prompt) from the history before it.

    A list that ends in a tool result has no new user turn. The framework answers an
    empty prompt from the transcript alone, which is what an agent loop needs.
    """
    if messages and isinstance(messages[-1], HumanMessage):
        return list(messages[:-1]), message_text(messages[-1])
    return list(messages), ""


def to_transcript(
    messages: Sequence[BaseMessage],
    default_instructions: Optional[str] = None,
) -> dict[str, Any]:
    system = [message_text(m) for m in messages if isinstance(m, SystemMessage)]
    instructions = "\n\n".join(system) if system else default_instructions
    entries: list[dict[str, Any]] = []
    if instructions:
        entries.append({"role": "instructions", "id": _new_id(), "contents": _text(instructions)})

    tool_names: dict[str, str] = {}
    for message in messages:
        if isinstance(message, SystemMessage):
            continue
        if isinstance(message, HumanMessage) or (
            isinstance(message, ChatMessage) and message.role == "user"
        ):
            entries.append(
                {
                    "role": "user",
                    "id": _new_id(),
                    "options": {},
                    "contents": _text(message_text(message)),
                }
            )
        elif isinstance(message, AIMessage):
            if text := message_text(message):
                entries.append(
                    {"role": "response", "id": _new_id(), "assets": [], "contents": _text(text)}
                )
            if message.tool_calls:
                calls = []
                for call in message.tool_calls:
                    call_id = call["id"] or _new_id()
                    tool_names[call_id] = call["name"]
                    calls.append(
                        {
                            "id": call_id,
                            "name": call["name"],
                            "arguments": json.dumps(call["args"], ensure_ascii=False),
                        }
                    )
                entries.append({"role": "response", "id": _new_id(), "toolCalls": calls})
        elif isinstance(message, ToolMessage):
            text = message_text(message)
            if message.status == "error" and "error" not in text.lower():
                text = f"Error: {text}"
            entries.append(
                {
                    "role": "tool",
                    "id": message.tool_call_id,
                    "toolCallID": message.tool_call_id,
                    "toolName": message.name or tool_names.get(message.tool_call_id, "tool"),
                    "contents": _text(text),
                }
            )
        else:
            raise ValueError(f"Unsupported message type: {type(message).__name__}")
    return wrap_entries(entries)


def wrap_entries(entries: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "version": 1,
        "type": "FoundationModels.Transcript",
        "transcript": {"entries": entries},
    }


def message_text(message: BaseMessage) -> str:
    if isinstance(message.content, str):
        return message.content
    parts = []
    for block in message.content:
        if isinstance(block, str):
            parts.append(block)
        elif block.get("type") == "text":
            parts.append(block["text"])
        elif block.get("type") not in _IGNORED_BLOCKS:
            raise ValueError(
                f"ChatAppleFoundationModels accepts text only, got a {block.get('type')!r} block"
            )
    return "".join(parts)


def _text(text: str) -> list[dict[str, Any]]:
    return [{"type": "text", "id": _new_id(), "text": text}]


def _new_id() -> str:
    return str(uuid.uuid4())
