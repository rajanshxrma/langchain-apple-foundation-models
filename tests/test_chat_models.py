"""On-device tests, no mocks. Requires macOS 26+ with Apple Intelligence enabled."""

import apple_fm_sdk as fm
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from langchain_apple_foundation_models import ChatAppleFoundationModels


@pytest.fixture(autouse=True)
def _skip_if_unavailable():
    available, reason = fm.SystemLanguageModel().is_available()
    if not available:
        pytest.skip(f"Apple Intelligence not available on this machine: {reason}")


@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    raise AssertionError("the model must request the call, never run it")


def test_basic_invoke():
    result = ChatAppleFoundationModels().invoke("Reply with exactly the word: pong")
    assert "pong" in result.content.lower()
    assert result.usage_metadata["input_tokens"] > 0
    assert result.usage_metadata["output_tokens"] > 0


def test_tool_loop():
    llm = ChatAppleFoundationModels(temperature=0).bind_tools([get_weather])
    question = HumanMessage("What's the weather in Austin?")
    request = llm.invoke([question])
    (call,) = request.tool_calls
    assert call["name"] == "get_weather"
    assert "austin" in call["args"]["city"].lower()

    answer = llm.invoke(
        [question, request, ToolMessage("Hail, 41F", tool_call_id=call["id"], name="get_weather")]
    )
    assert "41" in answer.content


def test_parallel_tool_calls():
    llm = ChatAppleFoundationModels(temperature=0).bind_tools([get_weather])
    result = llm.invoke("What is the weather in Austin and in Boston?")
    assert sorted(c["args"]["city"].split(",")[0] for c in result.tool_calls) == ["Austin", "Boston"]


def test_tool_choice_forces_one_of_several_tools():
    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    llm = ChatAppleFoundationModels(temperature=0).bind_tools(
        [get_weather, add], tool_choice="any"
    )
    (call,) = llm.invoke("What is 2 plus 40?").tool_calls
    assert call["name"] == "add"
    assert sorted(call["args"].values()) == [2, 40]


def test_history_comes_from_the_message_list():
    llm = ChatAppleFoundationModels(temperature=0)
    history = [
        SystemMessage("Answer in one word."),
        HumanMessage("My dog is called Pixel."),
        AIMessage("Noted."),
        HumanMessage("What is my dog called?"),
    ]
    assert "pixel" in llm.invoke(history).content.lower()
    # The same instance keeps nothing from the call above.
    assert "pixel" not in llm.invoke("What is my dog called?").content.lower()


def test_batch_items_do_not_share_history():
    llm = ChatAppleFoundationModels(temperature=0)
    results = llm.batch([f"Reply with only this number: {n}" for n in (17, 42, 99)])
    assert [r.content.strip().strip(".") for r in results] == ["17", "42", "99"]


def test_structured_output_nested():
    schema = {
        "title": "Recipe",
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "difficulty": {"type": "string", "enum": ["easy", "hard"]},
            "ingredients": {
                "type": "array",
                "maxItems": 3,
                "items": {
                    "title": "Ingredient",
                    "type": "object",
                    "properties": {"item": {"type": "string"}, "grams": {"type": "integer"}},
                    "required": ["item", "grams"],
                },
            },
        },
        "required": ["name", "difficulty", "ingredients"],
    }
    result = ChatAppleFoundationModels().with_structured_output(schema).invoke("Pancakes recipe")
    assert result["difficulty"] in ("easy", "hard")
    assert 1 <= len(result["ingredients"]) <= 3
    assert all(isinstance(i["grams"], int) for i in result["ingredients"])


def test_streaming():
    chunks = list(ChatAppleFoundationModels().stream("Count from 1 to 5."))
    assert len([c for c in chunks if c.content]) > 1


def test_stop_sequence_cuts_invoke_and_stream():
    llm = ChatAppleFoundationModels(temperature=0)
    prompt = "Print exactly: alpha, beta, gamma, delta"
    assert "gamma" not in llm.invoke(prompt, stop=["gamma"]).content
    streamed = "".join(c.content for c in llm.stream(prompt, stop=["gamma"]))
    assert "beta" in streamed
    assert "gam" not in streamed
