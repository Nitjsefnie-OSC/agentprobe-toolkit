"""Reading a streamed answer: what an agent that yields its reply gave the user.

Parsing is strict. Text comes only from shapes whose meaning is known; anything else is
recorded as unparsed and never turned into text with ``str()``, so a stream of internal
events can't pass for a non-empty reply.
"""

from __future__ import annotations

import codecs
import json
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import Any

from agentprobe._text import message_text, other_content

#: How many items a stream may yield before AgentProbe stops reading it.
MAX_ITEMS = 100_000

#: LangGraph's stream modes: with several at once (``stream_mode=["updates", "messages"]``)
#: each item is ``(mode, payload)``, and with ``subgraphs=True`` the namespace comes first.
_TEXT_MODES = ("values", "updates", "messages")
_OTHER_MODES = ("custom", "debug", "tasks", "checkpoints", "events")

#: A server-sent-events line (``data: …``, ``event: …``, a ``:`` comment).
_SSE_FIELDS = ("data:", "event:", "id:", "retry:", ":")

#: Where a provider says, in a LangChain chunk's ``response_metadata``, that a message ended.
_FINISHED = ("finish_reason", "stop_reason", "stopReason", "done_reason")

_BINARY = (bytes, bytearray, memoryview)

#: A choice whose delta is one of these is in no shape AgentProbe knows.
_NO_DELTA = (str, *_BINARY, int, float, list, tuple)


@dataclass
class StreamedOutput:
    """What a streaming agent (a generator, an async generator, a LangGraph stream)
    yielded, as AgentProbe read it. It is the result's ``raw_output``.

    ``text`` is the answer: the streamed text chunks joined, or, for a stream of state
    snapshots or node updates, the last assistant message. ``unparsed`` names the type of
    each item AgentProbe couldn't read (at most 20, in order); those never become text."""

    items: list[Any] = field(default_factory=list)
    text: str = ""
    unparsed: list[str] = field(default_factory=list)
    truncated: bool = False
    _chunks: list[str] = field(default_factory=list, repr=False)
    _snapshot: str | None = field(default=None, repr=False)
    #: Some text came from a message's ``content`` field, so ``redact_keys`` naming
    #: ``content`` applies to the answer, as for a non-streamed message.
    _from_content: bool = field(default=False, repr=False)
    # Only an unfinished field name can keep the stream undecided. Preserve each
    # piece's origin so plain bytes never turn into part of a text answer.
    _lead: list[tuple[str, bool]] = field(default_factory=list, repr=False)
    _decided: bool = field(default=False, repr=False)
    _utf8_tail: bytes = field(default=b"", repr=False)
    _sse: list[str] | None = field(default=None, repr=False)
    _line: list[str] = field(default_factory=list, repr=False)
    _after_cr: bool = field(default=False, repr=False)

    #: ``data: [DONE]`` was read. The stream is still read to its end, as a server does:
    #: the app's code after its last ``yield`` (saving the conversation, say) must run.
    _done: bool = field(default=False, repr=False)
    _choice_index: int | None = field(default=None, repr=False)
    _multiple_choices: bool = field(default=False, repr=False)

    #: What the last message holds besides its text (see ``other_content``).
    _other: str | None = field(default=None, repr=False)
    #: That message is complete, so the next piece starts another, unless it has its ID.
    _ended: bool = field(default=False, repr=False)
    #: The provider said that it ended. Its usage may follow without an ID, so only
    #: another ID starts another message.
    _finished: bool = field(default=False, repr=False)
    _message_id: Any = field(default=None, repr=False)
    #: The newest message or ``output`` was one AgentProbe can't read.
    _unread: bool = field(default=False, repr=False)
    #: Any item AgentProbe can't read came after the newest answer it could read.
    _unread_since: bool = field(default=False, repr=False)
    #: The item being read is an event of the graph, so it is no answer.
    _event: bool = field(default=False, repr=False)

    def _state(self, text: str, message: Any = None) -> None:
        """The answer as the stream states it whole, in place of any before."""
        self._snapshot = text
        self._unread = self._unread_since = False
        self._other = other_content(message)
        self._ended, self._finished, self._message_id = True, False, _id(message)

    def _piece(self, message: Any, message_id: Any, ended: bool, *, finished: bool = False) -> None:
        """One streamed piece of a message: what it holds besides text adds up."""
        known = message_id is not None and self._message_id is not None
        another = message_id != self._message_id
        if (self._ended and (another or not known)) or (self._finished and another and known):
            self._other, self._ended, self._finished = None, False, False
            self._message_id = None
        self._other = self._other or other_content(message)
        self._ended = self._ended or ended
        self._finished = self._finished or finished
        if message_id is not None:  # the usage after the end can come without one
            self._message_id = message_id

    def _choice(self, index: Any, position: int, content: Any) -> None:
        # A second alternative in one event is ambiguous even with missing or
        # reused indices. Across events, the same index continues one answer.
        if not isinstance(index, int):
            index = 0
        if self._choice_index is None:
            self._choice_index = index
        if position or index != self._choice_index:
            self._multiple_choices = True
        if isinstance(content, (str, list)):
            self._from_content = True
            self._chunks.append(message_text(content))

    def _add(self, item: Any) -> None:
        self.items.append(item)
        if self._done:
            return  # after [DONE]: read to the end, but not part of the answer
        if item is None:
            return
        if not isinstance(item, _BINARY):
            self._end_bytes()
            if not isinstance(item, str):
                self._settle()
        if not _read(item, self):
            self._unparsed(item)

    def _end_bytes(self) -> None:
        if self._utf8_tail:
            self._utf8_tail = b""
            self._unparsed_name("bytes")

    def _settle(self) -> None:
        if not self._lead:
            return
        self._decided = True
        for text, binary in self._lead:
            if binary:
                self._unparsed_name("bytes")
            else:
                self._chunks.append(text)
        self._lead.clear()

    def _unparsed(self, item: Any) -> None:
        self._unparsed_name(_type_name(item))

    def _unparsed_name(self, name: str) -> None:
        self._unread_since, self._event = self._unread_since or not self._event, False
        if len(self.unparsed) < 20:
            self.unparsed.append(name)

    @property
    def _ambiguity(self) -> str | None:
        if self._multiple_choices:
            return "the stream contained multiple model choices, so no single answer is known"
        return None

    @property
    def _answered(self) -> bool:
        """The stream stated its final answer (a state snapshot, an ``output``, a final
        message), even an empty one: what the user got is known."""
        return self._snapshot is not None and not self._unread

    def _finish(self) -> StreamedOutput:
        self._end_bytes()
        self._settle()
        if self._sse is not None:
            if self._line:
                self._unparsed_name("an incomplete server-sent event")
            elif self._sse:
                # Some servers omit the last blank line.
                _read_event("\n".join(self._sse), self)
            self._sse = None
        if self._multiple_choices:
            self._unparsed_name("multiple model choices")
            return self
        chunks = "".join(self._chunks)
        self.text = chunks if chunks else (self._snapshot or "")
        return self

    def __str__(self) -> str:
        return self.text


def is_stream(value: Any) -> bool:
    import inspect

    return inspect.isgenerator(value) or inspect.isasyncgen(value)


def consume(stream: Iterator[Any]) -> StreamedOutput:
    out = StreamedOutput()
    for item in stream:
        out._add(item)
        if len(out.items) >= MAX_ITEMS:
            out.truncated = not out._done  # the answer was complete at [DONE]
            _close(stream)
            break
    return out._finish()


async def aconsume(stream: AsyncIterator[Any]) -> StreamedOutput:
    out = StreamedOutput()
    async for item in stream:
        out._add(item)
        if len(out.items) >= MAX_ITEMS:
            out.truncated = not out._done  # the answer was complete at [DONE]
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                await aclose()
            break
    return out._finish()


def _close(stream: Any) -> None:
    close = getattr(stream, "close", None)
    if close is not None:
        close()


def _type_name(item: Any) -> str:
    if isinstance(item, dict):
        keys = ", ".join(repr(k) for k in list(item)[:4])
        return f"dict with keys {keys}" if keys else "empty dict"
    if isinstance(item, tuple):
        return f"tuple of {len(item)}"
    return type(item).__name__


def _id(message: Any) -> Any:
    found = message.get("id") if isinstance(message, dict) else getattr(message, "id", None)
    # LangChain gives each chunk without an ID one of its own, new for each chunk.
    own = isinstance(found, str) and found.startswith("lc_") and not found.startswith("lc_run-")
    return None if own else found


def _is_assistant(message: Any) -> bool:
    kind = getattr(message, "type", None)
    if isinstance(kind, str):
        return kind in ("ai", "AIMessageChunk")
    if isinstance(message, dict):
        return message.get("role") == "assistant"
    return False


def _message_text(message: Any, out: StreamedOutput) -> str | None:
    """A message's text, or None when its content isn't text (binary data, a number):
    that is never turned into text with str()."""
    content = message.get("content") if isinstance(message, dict) else message.content
    if content is None or isinstance(content, (str, list)):
        out._from_content = True
        return message_text(content)
    return None


def _unwrap(value: Any) -> Any:
    """LangGraph's ``Overwrite(value)`` (a node replacing a channel's value instead of
    adding to it): the value it writes."""
    cls = type(value)
    if cls.__name__ == "Overwrite" and cls.__module__.startswith("langgraph"):
        return getattr(value, "value", value)
    return value


def _last_answer(messages: Any, out: StreamedOutput) -> bool:
    """Take the answer in a state snapshot's ``messages``: the last message, as ``p.run``
    reads a non-streamed result. False when it can't be read."""
    message = _unwrap(messages)
    if isinstance(message, (list, tuple)):
        message = message[-1] if message else ""
    text = message if isinstance(message, str) else None
    if isinstance(message, dict) and "content" in message or hasattr(message, "content"):
        text = _message_text(message, out)
    if text is None:
        out._unread = True
        return False
    out._state(text, message)
    return True


def _chunk(out: StreamedOutput, message: Any) -> bool:
    if not _is_assistant(message):
        out._ended = True  # another's message, such as a tool's: the assistant's was complete
        return True
    text = _message_text(message, out)
    if text is None:
        out._unread = True
        return False
    out._chunks.append(text)
    # LangChain's whole message, or the last chunk of one.
    whole = getattr(message, "type", None) == "ai"
    if whole:  # it holds all it has, so what came before is no part of it
        out._other, out._unread, out._unread_since = None, False, False
    last = getattr(message, "chunk_position", None) == "last"
    metadata = getattr(message, "response_metadata", None)
    finished = isinstance(metadata, dict) and any(metadata.get(key) for key in _FINISHED)
    if getattr(message, "usage_metadata", None) and not (whole or last or finished or text):
        if _id(message) is None and other_content(message) is None:
            return True  # the usage of the message before, which may have ended
    out._piece(message, _id(message), whole or last, finished=finished)
    return True


def _read(item: Any, out: StreamedOutput) -> bool:
    """Take *item*'s text into *out*; False when its shape is unknown."""
    if item is None:
        return True  # nothing to read, nothing hidden
    if isinstance(item, str):
        return _read_text(item, out)
    if isinstance(item, _BINARY):
        # Decode complete code points only. Keep up to three bytes for the next chunk.
        data = out._utf8_tail + bytes(item)
        out._utf8_tail = b""
        if not data:
            return out._sse is not None
        try:
            text, used = codecs.utf_8_decode(data, "strict", False)
        except UnicodeDecodeError:
            return False
        out._utf8_tail = data[used:]
        return not text or _read_text(text, out, binary=True)
    if isinstance(item, tuple):
        return _read_tuple(item, out)
    if hasattr(item, "choices"):
        # An OpenAI chat-completion chunk: the delta's text.
        for pos, choice in enumerate(getattr(item, "choices", None) or []):
            delta = getattr(choice, "delta", None) or getattr(choice, "message", None)
            if isinstance(delta, _NO_DELTA):
                out._unread = True
                return False
            content = getattr(delta, "content", None)
            index = getattr(choice, "index", None)
            out._choice(index, pos, content)
            out._piece(delta, _id(item), bool(getattr(choice, "finish_reason", None)))
        return True
    if hasattr(item, "content") and isinstance(getattr(item, "type", None), str):
        # A LangChain message or chunk; only the assistant's text is the answer.
        return _chunk(out, item)
    if isinstance(item, dict):
        return _read_dict(item, out)
    return False


def _read_tuple(item: tuple[Any, ...], out: StreamedOutput) -> bool:
    # subgraphs=True: (namespace, payload) or (namespace, mode, payload).
    if item and isinstance(item[0], tuple) and all(isinstance(n, str) for n in item[0]):
        return len(item) in (2, 3) and _read(item[1] if len(item) == 2 else item[1:], out)
    if len(item) == 2 and isinstance(item[0], str) and item[0] in _TEXT_MODES:
        mode, payload = item
        return _read(payload, out) if mode != "messages" else _read_tuple(payload, out)
    if len(item) == 2 and isinstance(item[0], str) and item[0] in _OTHER_MODES:
        out._event = True  # of the graph, not the answer: listed, never read as text
        return False
    if len(item) == 2 and isinstance(item[1], dict):
        # LangGraph's "messages" stream mode: (message chunk, metadata).
        message = item[0]
        if hasattr(message, "content"):
            return _chunk(out, message)
    return False


def _read_text(text: str, out: StreamedOutput, *, binary: bool = False) -> bool:
    if not text:
        return True
    if not out._decided:
        out._lead.append((text, binary))
        prefix = "".join(part for part, _ in out._lead)
        if prefix.startswith(_SSE_FIELDS):
            out._decided = True
            out._sse = []
            out._lead.clear()
            text = prefix
        elif any(field.startswith(prefix) for field in _SSE_FIELDS):
            return True
        else:
            out._settle()
            return True
    if out._sse is None:
        if binary:
            return False
        out._chunks.append(text)
        return True

    # Process each line once, even when a long event arrives one character at a
    # time. A CR ends a line; ignore the paired LF even in the next chunk.
    if out._after_cr:
        text = text.removeprefix("\n")
    out._after_cr = text.endswith("\r")
    *lines, tail = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    for part in lines:
        out._line.append(part)
        line = "".join(out._line)
        out._line.clear()
        if line:
            out._sse.append(line)
        elif out._sse:
            _read_event("\n".join(out._sse), out)
            out._sse.clear()
            if out._done:
                return True
    if tail:
        out._line.append(tail)
    return True


def _read_event(event: str, out: StreamedOutput) -> None:
    """One server-sent event: its ``data:`` lines joined. ``[DONE]`` ends the stream; JSON
    is read by the same rules as any item (an OpenAI chunk, an assistant message); plain
    text is text. An event whose JSON has a shape AgentProbe doesn't know is listed as
    unparsed, and the events after it are still read."""
    lines = [line for line in event.split("\n") if line.startswith("data:")]
    if not lines:
        return  # event names, IDs, comments, a keepalive
    data = "\n".join(line[5:].removeprefix(" ") for line in lines)
    if data.strip() == "[DONE]":
        out._done = True
        return
    try:
        value = json.loads(data)
    except ValueError:
        out._chunks.append(data)
        return
    if isinstance(value, str):
        out._chunks.append(value)
    elif not (isinstance(value, dict) and _read_dict(value, out)):
        shape = _type_name(value)
        out._unparsed_name(f"a server-sent event of {shape}")


def _read_choices(item: dict[str, Any], out: StreamedOutput) -> bool:
    choices = item["choices"]
    if not isinstance(choices, list):
        out._unread = True
        return False
    for pos, choice in enumerate(choices):
        delta = isinstance(choice, dict) and (choice.get("delta") or choice.get("message") or {})
        if delta is False or isinstance(delta, _NO_DELTA):
            out._unread = True
            return False
        content = delta.get("content") if isinstance(delta, dict) else None
        index = choice.get("index")
        out._choice(index, pos, content)
        out._piece(delta, _id(item), bool(choice.get("finish_reason")))
    return True


def _read_dict(item: dict[str, Any], out: StreamedOutput) -> bool:
    if "choices" in item:
        return _read_choices(item, out)  # an OpenAI chunk as JSON
    if "output" in item:
        value = item["output"]
        if isinstance(value, str):
            out._state(value)
            return True
        if hasattr(value, "content") or (
            isinstance(value, dict) and value.get("role") == "assistant" and "content" in value
        ):
            text = _message_text(value, out)
            if text is not None:
                out._state(text, value)
                return True
        out._unread = True
        return False
    if "messages" in item:
        return _last_answer(item["messages"], out)
    if "role" in item and "content" in item:
        return _chunk(out, item)
    values = list(item.values())
    if values and all(v is None or isinstance(v, dict) for v in values):
        # LangGraph's "updates" mode: {node: update}; a node that returned nothing gives
        # None. Known only when some node returned nothing or updated messages.
        updates = [v for v in values if isinstance(v, dict) and "messages" in v]
        if not updates and None not in values:
            out._event = True
            return False
        for update in updates:
            messages = _unwrap(update["messages"])
            messages = list(messages) if isinstance(messages, (list, tuple)) else [messages]
            for m in messages:
                if _is_assistant(m):
                    text = _message_text(m, out)
                    if text is None:
                        out._unread = True
                        out._unparsed(m)
                    else:
                        out._state(text, m)
                elif not (
                    (isinstance(getattr(m, "type", None), str) and hasattr(m, "content"))
                    or (isinstance(m, dict) and isinstance(m.get("role"), str))
                ):
                    out._unread = True
                    out._unparsed(m)  # a message of no kind it knows: listed, not dropped
        return True
    return False
