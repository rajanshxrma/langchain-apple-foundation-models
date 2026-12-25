# langchain-apple-foundation-models

[![PyPI](https://img.shields.io/pypi/v/langchain-apple-foundation-models)](https://pypi.org/project/langchain-apple-foundation-models/)

Use Apple's on-device Foundation Models as a drop-in LangChain chat model. Runs fully offline on macOS 26+ Apple Silicon -- no API key, no network call, no per-token cost.

![demo](assets/demo.gif)

```python
from langchain_apple_foundation_models import ChatAppleFoundationModels

llm = ChatAppleFoundationModels()
llm.invoke("What is the capital of France?")
```

## Install

```
pip install langchain-apple-foundation-models
```

Requires macOS 26+ with Apple Intelligence enabled and Apple Silicon. Apple ships its Python SDK as source only, so `pip` builds it: install Xcode 26+ first.

## Why

Apple ships a Python SDK for its on-device model ([`apple-fm-sdk`](https://github.com/apple/python-apple-fm-sdk)), but there was no LangChain provider for it -- meaning none of LangChain's chains, agents, or tool-calling abstractions could target Apple's on-device model. This closes that gap.

## Features

- **Tool calling**: `.bind_tools([...])` returns the model's requested calls, parallel ones included, as `tool_calls`; your agent runs them. `tool_choice` is supported.
- **Structured output**: `.with_structured_output(schema)` for JSON Schema, Pydantic or TypedDict, enforced by Apple's guided generation.
- **Streaming**: `.stream(...)` yields text as it's generated.
- **Message history**: every call replays the message list into a fresh native session, so edited histories, tool results and batches behave as with any other chat model.
- **Token usage**: `usage_metadata` counted with Apple's own tokenizer.
- Zero network calls -- generation happens entirely on-device.

## Architecture

```mermaid
flowchart LR
    App["Your LangChain code<br/>chains / agents / tools"] -->|".invoke() .stream() .bind_tools()"| Provider["ChatAppleFoundationModels"]
    Provider --> SDK["apple-fm-sdk<br/>(Apple's Python SDK)"]
    SDK --> FM["Foundation Models framework<br/>on-device, Apple Silicon"]
    FM -.->|"no network call, ever"| SDK
```

`ChatAppleFoundationModels` implements LangChain's standard chat model interface, so it drops into any existing chain, agent, or tool-calling setup as a swap-in for a cloud provider -- the only difference is generation happens on-device.

## Example: tool calling

```python
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_apple_foundation_models import ChatAppleFoundationModels

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"The weather in {city} is sunny and 72F."

llm = ChatAppleFoundationModels().bind_tools([get_weather])
messages = [HumanMessage("What's the weather in Austin?")]
request = llm.invoke(messages)
results = [get_weather.invoke(call) for call in request.tool_calls]
llm.invoke([*messages, request, *results]).content
```

Up to 0.2.0, Apple's framework ran bound tools itself and `invoke` returned the final answer. The model now only requests the call, which is the contract LangChain agents rely on.

## Tests

`pytest` runs LangChain's own `langchain-tests` suite plus this package's tests against the on-device model. All standard integration tests that apply pass; the skipped ones cover images, audio, PDFs and model overrides. One standard unit test, `test_serdes`, is an expected failure: `langchain-core` refuses to load any class outside its built-in list, so the same round trip is tested with the class allowed explicitly.

## Known limitations

- Apple's context window is 4,096 tokens, history and tool definitions included.
- With tools bound or a schema set, `.stream()` yields one chunk: the SDK streams plain text only.
- Guided generation has no union types, free-form dictionaries or non-string enums. Those schemas raise an error.
- Parallel calls are safe but share one on-device model, so they add no throughput.
- Text only. No support (yet) for Apple's Private Cloud Compute models.

If this was useful to you, a star on the repo helps other people find it.

## License

MIT
