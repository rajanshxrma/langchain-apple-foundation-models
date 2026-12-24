"""LangChain chat model backed by Apple's on-device Foundation Models framework."""

from __future__ import annotations

import asyncio
import functools
import json
import queue
import threading
import uuid
from operator import itemgetter
from typing import Any, Callable, Iterator, List, Literal, Optional, Sequence, Type, TypeVar, Union

import apple_fm_sdk as fm
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.output_parsers import JsonOutputParser, PydanticOutputParser
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.runnables import Runnable, RunnableMap, RunnablePassthrough
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_json_schema, convert_to_openai_tool
from langchain_core.utils.pydantic import is_basemodel_subclass
from pydantic import Field

from langchain_apple_foundation_models._schema import to_generation_schema
from langchain_apple_foundation_models._transcript import (
    split_prompt,
    to_transcript,
    wrap_entries,
)

T = TypeVar("T")


@functools.lru_cache(maxsize=1)
def _model_name() -> str:
    """The on-device model's own name, e.g. "AFM 3 Core"; older systems do not report one."""
    try:
        return fm.SystemLanguageModel().variant.display_name or "apple-foundation-model"
    except Exception:
        return "apple-foundation-model"


class _CapturingTool(fm.Tool):
    """Advertises a tool to the model, but never runs it.

    Apple's framework executes tools itself, inside `respond()`. LangChain's contract is the
    opposite: the model only *requests* a call and the caller (an agent, a graph) runs it. So
    this tool reports that it was called and then parks until the generation has been
    cancelled; the requested calls are read from the session transcript.
    """

    def __init__(self, function: dict[str, Any], on_call: Callable[[], None]) -> None:
        self.name = function["name"]
        self.description = function.get("description") or function["name"]
        self._parameters = to_generation_schema(
            function.get("parameters") or {}, name=f"{self.name}_arguments"
        )
        self._on_call = on_call
        self._unblocked = threading.Event()
        super().__init__()

    @property
    def arguments_schema(self) -> fm.GenerationSchema:
        return self._parameters

    async def call(self, args: fm.GeneratedContent) -> str:
        self._on_call()
        # The SDK runs this on a thread of its own, so blocking here blocks nothing else.
        self._unblocked.wait()
        return ""

    def unblock(self) -> None:
        self._unblocked.set()


class ChatAppleFoundationModels(BaseChatModel):
    """Chat model wrapping Apple's on-device Foundation Models framework.

    Requires macOS 26+ with Apple Intelligence enabled. Runs entirely
    on-device -- no network calls, no API key.

    Every call is stateless: the message list is replayed into a fresh native session, so
    edited histories, tool results and concurrent calls behave as they do for any other
    LangChain chat model.

    Example:
        .. code-block:: python

            from langchain_apple_foundation_models import ChatAppleFoundationModels

            llm = ChatAppleFoundationModels()
            llm.invoke("What is the capital of France?")
    """

    instructions: Optional[str] = Field(default=None)
    """System prompt used when the message list carries no SystemMessage."""
    temperature: Optional[float] = Field(default=None)
    max_tokens: Optional[int] = Field(default=None)
    stop: Optional[List[str]] = Field(default=None)

    @property
    def _llm_type(self) -> str:
        return "apple-foundation-models"

    @classmethod
    def is_lc_serializable(cls) -> bool:
        return True

    def _get_ls_params(self, stop: Optional[List[str]] = None, **kwargs: Any) -> Any:
        params = super()._get_ls_params(stop=stop, **kwargs)
        # There's only one on-device model -- no real "model override" concept
        # -- but honor an explicit `model=` kwarg if a caller passes one
        # anyway, so traces reflect what was actually asked for.
        params["ls_model_name"] = kwargs.get("model", _model_name())
        return params

    # -- generation -------------------------------------------------------------------

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        return _run_in_thread(self._respond(messages, stop, **kwargs))

    async def _agenerate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        return await self._respond(messages, stop, **kwargs)

    async def _respond(
        self, messages: List[BaseMessage], stop: Optional[List[str]], **kwargs: Any
    ) -> ChatResult:
        functions = [t["function"] for t in kwargs.get("tools") or []]
        choice = _normalize_tool_choice(kwargs.get("tool_choice"), functions)
        if schema := kwargs.get("response_schema"):
            message = await self._respond_structured(messages, schema, **kwargs)
        elif functions and choice not in (None, "auto", "none"):
            message = await self._respond_forced_tool(messages, functions, choice, **kwargs)
        else:
            message = await self._respond_free(
                messages, stop, [] if choice == "none" else functions, **kwargs
            )
        return ChatResult(generations=[ChatGeneration(message=message)])

    async def _respond_free(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]],
        functions: list[dict[str, Any]],
        **kwargs: Any,
    ) -> AIMessage:
        loop = asyncio.get_running_loop()
        tool_called = asyncio.Event()
        tools = [
            _CapturingTool(f, lambda: loop.call_soon_threadsafe(tool_called.set))
            for f in functions
        ]
        session, prompt = await self._open_session(messages, tools)
        response = asyncio.create_task(session.respond(prompt, options=self._options(**kwargs)))
        called = asyncio.create_task(tool_called.wait())
        try:
            await asyncio.wait({response, called}, return_when=asyncio.FIRST_COMPLETED)
            if not response.done():
                # The framework records a whole turn of (possibly parallel) calls before it
                # runs the first one, so the transcript is complete by now.
                entries = await _entries(session)
                return AIMessage(
                    content="",
                    tool_calls=_tool_calls(entries[-1]),
                    **await self._metadata(entries, finish_reason="tool_calls"),
                )
            text = response.result()
        finally:
            called.cancel()
            if not response.done():
                response.cancel()
                await asyncio.sleep(0)  # let the cancellation reach the native task first
                for tool in tools:
                    tool.unblock()
                await asyncio.gather(response, return_exceptions=True)
        text, stopped = _cut_at_stop(text, self._stops(stop))
        return AIMessage(
            content=text,
            **await self._metadata(
                await _entries(session), finish_reason="stop" if stopped else None
            ),
        )

    async def _respond_structured(
        self, messages: List[BaseMessage], schema: dict[str, Any], **kwargs: Any
    ) -> AIMessage:
        content, metadata = await self._guided(messages, schema, **kwargs)
        return AIMessage(content=json.dumps(content, ensure_ascii=False), **metadata)

    async def _respond_forced_tool(
        self,
        messages: List[BaseMessage],
        functions: list[dict[str, Any]],
        choice: str,
        **kwargs: Any,
    ) -> AIMessage:
        """Honor `tool_choice` by constraining the output to the tool's own argument schema.

        The Python SDK does not expose the framework's tool-calling mode, and guided
        generation is the stronger guarantee anyway: the model cannot answer in prose.
        """
        by_name = {f["name"]: f for f in functions}
        if choice == "any" and len(functions) > 1:
            menu = "\n".join(f"- {f['name']}: {f.get('description', '')}" for f in functions)
            pick = {
                "title": "ToolChoice",
                "description": f"The tool that best answers the user.\n{menu}",
                "type": "object",
                "properties": {"tool": {"type": "string", "enum": list(by_name)}},
                "required": ["tool"],
            }
            choice = (await self._guided(messages, pick, **kwargs))[0]["tool"]
        elif choice == "any":
            choice = functions[0]["name"]
        function = by_name[choice]
        parameters = function.get("parameters") or {}
        args, metadata = {}, {"response_metadata": self._response_metadata("tool_calls")}
        if parameters.get("properties"):
            schema = {
                **parameters,
                "title": f"{choice}_arguments",
                "description": f"Arguments for {choice}: {function.get('description', '')}",
            }
            args, metadata = await self._guided(
                messages, schema, finish_reason="tool_calls", **kwargs
            )
        call = {"name": choice, "args": args, "id": str(uuid.uuid4()), "type": "tool_call"}
        return AIMessage(content="", tool_calls=[call], **metadata)

    async def _guided(
        self,
        messages: List[BaseMessage],
        schema: dict[str, Any],
        finish_reason: Optional[str] = None,
        **kwargs: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        generation_schema = to_generation_schema(schema)
        # The on-device model's constrained decoding occasionally fails to
        # produce schema-conformant output on the first attempt (a known
        # characteristic of the smaller on-device model, not transient
        # infra flakiness) -- one retry clears the large majority of these.
        for attempt in range(2):
            session, prompt = await self._open_session(messages)
            try:
                result = await session.respond(
                    prompt, schema=generation_schema, options=self._options(**kwargs)
                )
                break
            except fm.DecodingFailureError:
                if attempt:
                    raise
        content = json.loads(result.to_json())
        return content, await self._metadata(await _entries(session), finish_reason)

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        # Apple streams plain text only: guided generation is one-shot, and a streamed
        # response cannot be cancelled at a tool call. Those cases yield a single chunk.
        if kwargs.get("tools") or kwargs.get("response_schema"):
            message = self._generate(messages, stop, **kwargs).generations[0].message
            chunks: Iterator[AIMessageChunk] = iter([_as_chunk(message)])
        else:
            chunks = self._stream_text(messages, self._stops(stop), **kwargs)
        for message_chunk in chunks:
            chunk = ChatGenerationChunk(message=message_chunk)
            if run_manager:
                run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk

    def _stream_text(
        self, messages: List[BaseMessage], stops: List[str], **kwargs: Any
    ) -> Iterator[AIMessageChunk]:
        # The SDK's stream blocks its event loop between tokens, so it gets a thread and a
        # loop of its own and hands snapshots over a queue.
        items: queue.Queue = queue.Queue()
        closed = threading.Event()

        async def produce() -> None:
            session, prompt = await self._open_session(messages)
            async for snapshot in session.stream_response(prompt, self._options(**kwargs)):
                if closed.is_set():
                    return
                items.put(snapshot)
            items.put(await self._metadata(await _entries(session)))

        def run() -> None:
            try:
                asyncio.run(produce())
            except BaseException as exc:
                items.put(exc)

        threading.Thread(target=run, daemon=True).start()
        # Hold back enough text that a stop sequence split across two snapshots never leaks.
        hold = max((len(s) for s in stops), default=1) - 1
        sent, text = 0, ""
        try:
            while True:
                item = items.get()
                if isinstance(item, BaseException):
                    raise item
                if isinstance(item, dict):
                    yield AIMessageChunk(content=text[sent:], **item)
                    return
                text, stopped = _cut_at_stop(item, stops)
                if stopped:
                    yield AIMessageChunk(
                        content=text[sent:], response_metadata=self._response_metadata("stop")
                    )
                    return
                if (end := len(text) - hold) > sent:
                    yield AIMessageChunk(content=text[sent:end])
                    sent = end
        finally:
            closed.set()

    # -- helpers ----------------------------------------------------------------------

    async def _open_session(
        self, messages: List[BaseMessage], tools: Optional[List[fm.Tool]] = None
    ) -> tuple[fm.LanguageModelSession, str]:
        history, prompt = split_prompt(messages)
        transcript = await fm.Transcript.from_dict(to_transcript(history, self.instructions))
        return fm.LanguageModelSession.from_transcript(transcript, tools=tools), prompt

    def _options(self, **kwargs: Any) -> fm.GenerationOptions:
        return fm.GenerationOptions(
            temperature=kwargs.get("temperature", self.temperature),
            maximum_response_tokens=kwargs.get("max_tokens", self.max_tokens),
        )

    def _stops(self, stop: Optional[List[str]]) -> List[str]:
        return [s for s in (stop if stop is not None else self.stop) or [] if s]

    @staticmethod
    def _response_metadata(finish_reason: Optional[str]) -> dict[str, Any]:
        return {"model_name": _model_name(), "finish_reason": finish_reason or "stop"}

    async def _metadata(
        self, entries: list[dict[str, Any]], finish_reason: Optional[str] = None
    ) -> dict[str, Any]:
        if finish_reason is None and "maximumResponseTokens" in entries[-1].get("finishReason", ""):
            finish_reason = "length"
        out: dict[str, Any] = {"response_metadata": self._response_metadata(finish_reason)}
        if usage := await _count_tokens(entries):
            out["usage_metadata"] = usage
        return out

    # -- binding ----------------------------------------------------------------------

    def bind_tools(
        self,
        tools: Sequence[Union[dict[str, Any], type, Callable[..., Any], BaseTool]],
        *,
        tool_choice: Optional[Union[str, dict, bool]] = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        # Standard LangChain convention: bind_tools returns a RunnableBinding
        # (via Runnable.bind), not a mutated copy of the model itself -- the
        # broader ecosystem (agents, tracing, serialization) expects this
        # exact shape. _respond reads the tools back out of kwargs.
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], **kwargs)

    def with_structured_output(
        self,
        schema: Union[dict, Type[Any]],
        *,
        include_raw: bool = False,
        method: Literal["json_schema", "function_calling", "json_mode"] = "json_schema",
        **kwargs: Any,
    ) -> Any:
        # Every method maps to Apple's guided generation, which always enforces the schema.
        json_schema = convert_to_json_schema(schema)
        llm = self.bind(
            response_schema=json_schema,
            ls_structured_output_format={"kwargs": {"method": method}, "schema": json_schema},
        )
        if isinstance(schema, type) and is_basemodel_subclass(schema):
            parser: Any = PydanticOutputParser(pydantic_object=schema)
        else:
            parser = JsonOutputParser()
        if not include_raw:
            return llm | parser
        parsed = RunnablePassthrough.assign(
            parsed=itemgetter("raw") | parser, parsing_error=lambda _: None
        )
        failed = RunnablePassthrough.assign(parsed=lambda _: None)
        return RunnableMap(raw=llm) | parsed.with_fallbacks(
            [failed], exception_key="parsing_error"
        )


def _run_in_thread(coroutine: Any) -> Any:
    """Run a coroutine from sync code, whether or not the caller has a running loop."""
    outcome: dict[str, Any] = {}

    def run() -> None:
        try:
            outcome["value"] = asyncio.run(coroutine)
        except BaseException as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


async def _entries(session: fm.LanguageModelSession) -> list[dict[str, Any]]:
    return (await session.transcript.to_dict())["transcript"]["entries"]


async def _count_tokens(entries: list[dict[str, Any]]) -> Optional[UsageMetadata]:
    """Count with Apple's own tokenizer; the SDK reports no usage on a response.

    The last entry is what the model just produced; everything before it, tool
    definitions included, was input. Older systems cannot count, so usage is left out.
    """
    model = fm.SystemLanguageModel()
    try:
        total = await model.token_count(await fm.Transcript.from_dict(wrap_entries(entries)))
        prompt = await model.token_count(await fm.Transcript.from_dict(wrap_entries(entries[:-1])))
    except fm.FoundationModelsError:
        return None
    return UsageMetadata(input_tokens=prompt, output_tokens=total - prompt, total_tokens=total)


def _tool_calls(entry: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "name": call["name"],
            "args": json.loads(call["arguments"]),
            "id": call["id"],
            "type": "tool_call",
        }
        for call in entry["toolCalls"]
    ]


def _as_chunk(message: AIMessage) -> AIMessageChunk:
    return AIMessageChunk(
        content=message.content,
        tool_call_chunks=[
            tool_call_chunk(
                name=c["name"],
                args=json.dumps(c["args"], ensure_ascii=False),
                id=c["id"],
                index=i,
            )
            for i, c in enumerate(message.tool_calls)
        ],
        response_metadata=message.response_metadata,
        usage_metadata=message.usage_metadata,
    )


def _cut_at_stop(text: str, stops: List[str]) -> tuple[str, bool]:
    cuts = [i for s in stops if (i := text.find(s)) != -1]
    return (text[: min(cuts)], True) if cuts else (text, False)


def _normalize_tool_choice(choice: Any, functions: list[dict[str, Any]]) -> Optional[str]:
    """Reduce every LangChain/OpenAI spelling to None, "auto", "none", "any" or a tool name."""
    if isinstance(choice, dict):
        choice = choice.get("function", choice).get("name")
    if choice is True or choice == "required":
        return "any"
    if choice is False or choice is None:
        return None
    if choice not in ("auto", "none", "any") and choice not in {f["name"] for f in functions}:
        raise ValueError(f"tool_choice {choice!r} is not one of the bound tools")
    return choice
