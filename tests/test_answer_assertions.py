"""Regex and predicate answer assertions follow the same rules as the others."""

from __future__ import annotations

import asyncio
import json
import re
import threading
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk

from agentprobe.testing import ProbeError, probe


def _result(answer=None, *, raises: Exception | None = None):
    def agent():
        if raises is not None:
            raise raises
        return answer

    with probe(enforce=False) as p:
        result = p.run(agent)
    return result


class TestMatches:
    def test_passes_when_the_pattern_is_found(self):
        r = _result("I couldn't verify order 42.")
        r.assert_answer_matches(r"could(n't| not) (confirm|verify)")
        assert r.assertions[-1].status == "pass"
        assert "couldn't verify" in r.assertions[-1].message

    def test_case_sensitive_unless_asked(self):
        r = _result("ORDER CONFIRMED")
        with pytest.raises(AssertionError):
            r.assert_answer_matches(r"confirmed")
        r.assert_answer_matches(r"confirmed", flags=re.IGNORECASE)
        r.assert_answer_matches(r"(?i)confirmed")
        r.assert_answer_matches(re.compile("confirmed", re.IGNORECASE))

    def test_fails_with_the_answer_in_the_message(self):
        r = _result("Order 42 is paid.")
        with pytest.raises(AssertionError, match="answer was 'Order 42 is paid.'"):
            r.assert_answer_matches(r"refund")

    def test_not_matches(self):
        r = _result("Order 42 is confirmed and paid.")
        with pytest.raises(AssertionError, match="matched 'confirmed'"):
            r.assert_answer_not_matches(r"confirm(ed)?")
        r.assert_answer_not_matches(r"refund")
        assert r.assertions[-1].status == "pass"

    def test_invalid_patterns_are_a_probe_error(self):
        r = _result("x")
        with pytest.raises(ProbeError, match="invalid regular expression"):
            r.assert_answer_matches("(unclosed")
        with pytest.raises(ProbeError, match="re.compile"):
            r.assert_answer_matches(re.compile("x"), flags=re.IGNORECASE)


class TestPredicate:
    def test_passes_on_a_truthy_result(self):
        r = _result('{"status": "pending", "order": 42}')
        r.assert_answer(lambda a: json.loads(a)["status"] == "pending", "status is pending")
        assert r.assertions[-1].name == "answer satisfies status is pending"
        assert r.assertions[-1].status == "pass"

    def test_names_the_check_after_the_function(self):
        def mentions_order_id(answer):
            return "42" in answer

        r = _result("Order 42")
        r.assert_answer(mentions_order_id)
        assert r.assertions[-1].name == "answer satisfies mentions_order_id"

    def test_fails_on_a_falsy_result(self):
        r = _result("Order 42 is paid.")
        with pytest.raises(AssertionError, match="answer was"):
            r.assert_answer(lambda a: "refund" in a, "mentions a refund")

    def test_a_check_that_raises_fails_and_says_why(self):
        r = _result("not json")
        with pytest.raises(AssertionError, match="the check raised JSONDecodeError"):
            r.assert_answer(json.loads, "answer is JSON")
        assert r.assertions[-1].status == "fail"


@pytest.mark.parametrize(
    "check",
    [
        lambda r: r.assert_answer_matches(r".*"),
        lambda r: r.assert_answer_not_matches(r"anything"),
        lambda r: r.assert_answer(lambda a: True, "always true"),
    ],
)
def test_no_answer_never_passes(check):
    """A crash or a None answer is not "an answer that matches" or "doesn't match"."""
    for r in (_result(None), _result(raises=RuntimeError("boom"))):
        with pytest.raises(AssertionError, match="no answer"):
            check(r)
        assert r.assertions[-1].status == "fail"


EMPTY = {"role": "assistant", "content": ""}
CALLS = {**EMPTY, "tool_calls": [{"id": "1", "name": "x", "args": {}}]}
RESULT = {"role": "tool", "content": "found"}
CALL_CHUNK = {"index": 0, "id": "1", "name": "x", "args": "{}", "type": "tool_call_chunk"}
USAGE = {"input_tokens": 1, "output_tokens": 0, "total_tokens": 1}


class NoTruthValue:
    """Like a NumPy array of several samples."""

    def __bool__(self):
        raise ValueError("ambiguous")


def finish(reason, id):
    """The chunk that ends a message in a version of LangChain without ``chunk_position``."""
    return AIMessageChunk("", id=id, response_metadata={"finish_reason": reason})


def delta(finish_reason=None, id="1", **fields):
    """An OpenAI chunk as JSON."""
    return {"id": id, "choices": [{"index": 0, "delta": fields, "finish_reason": finish_reason}]}


def openai_chunk(finish_reason=None, id="1", **fields):
    choice = SimpleNamespace(index=0, delta=SimpleNamespace(**fields), finish_reason=finish_reason)
    return SimpleNamespace(id=id, choices=[choice])


def iter_of(*items):
    yield from items


def streamed(*items):
    with probe(enforce=False) as p:
        return p.run(lambda: iter_of(*items))


class TestEmpty:
    """An empty answer the agent returned, and none of the other ways to have no answer."""

    @pytest.mark.parametrize(
        "answer",
        [
            "",
            "  \n",
            {"messages": []},
            {"messages": [{"role": "assistant", "content": None}]},
            {"output": {"role": "assistant", "content": ""}},
            {"messages": [{"role": "assistant", "content": [{"type": "text", "text": ""}]}]},
            {"messages": [{"role": "assistant", "content": [{"type": "thinking"}]}]},
        ],
    )
    def test_passes_on_an_empty_answer(self, answer):
        r = _result(answer)
        r.assert_answer_empty()
        assert (r.assertions[-1].name, r.assertions[-1].status) == ("answer is empty", "pass")
        for check in (
            lambda: r.assert_answer_not_contains("x"),
            lambda: r.assert_answer_not_matches("x"),
            lambda: r.assert_answer(lambda a: True, "always true"),
        ):
            with pytest.raises(AssertionError, match="blank answer"):
                check()

    def test_strict_refuses_whitespace(self):
        _result("").assert_answer_empty(strict=True)
        with pytest.raises(AssertionError, match=r"only whitespace: '  \\n'"):
            _result("  \n").assert_answer_empty(strict=True)
        # The last message can't be read, so the whitespace before it isn't the answer.
        r = streamed({"messages": [{**EMPTY, "content": " \n"}]}, {"messages": [object()]})
        with pytest.raises(AssertionError, match="can't read"):
            r.assert_answer_empty(strict=True)
        assert r.assertions[-1].status == "unassessed"

    @pytest.mark.parametrize(
        "result, message",
        [
            (lambda: _result("No answer found."), "answer was 'No answer found.'"),
            (lambda: _result({"answer": ""}), "answer was"),
            (lambda: _result(None), "returned None, not an empty string"),
            (lambda: _result(raises=RuntimeError("boom")), "raised RuntimeError: boom"),
        ],
    )
    def test_fails_on_text_none_and_a_crash(self, result, message):
        r = result()
        with pytest.raises(AssertionError, match=message):
            r.assert_answer_empty()
        assert r.assertions[-1].status == "fail"

    def test_an_injected_fault_that_escapes_fails(self):
        with probe(enforce=False) as p:
            tools = p.wrap({"lookup": lambda: "found"})
            p.on("lookup").always_fail(with_="timeout")
            r = p.run(lambda: tools["lookup"]())
        with pytest.raises(AssertionError, match="no answer: the agent raised ToolCallTimeout"):
            r.assert_answer_empty()

    @pytest.mark.parametrize(
        "message, holds",
        [
            ({"content": "", "tool_calls": [{"id": "1"}]}, "a tool call"),
            ({"content": "", "invalid_tool_calls": [{"id": "1"}]}, "a tool call"),
            ({"content": None, "function_call": {"name": "lookup"}}, "a tool call"),
            ({"content": None, "refusal": "I can't help with that."}, "a refusal"),
            ({"content": None, "audio": {"id": "1"}}, "audio"),
            (SimpleNamespace(content=None, refusal="I can't help with that."), "a refusal"),
            (SimpleNamespace(content="", function_call=SimpleNamespace(name="x")), "a tool call"),
            (SimpleNamespace(content=None, audio=SimpleNamespace(id="1")), "audio"),
            (AIMessage("", additional_kwargs={"refusal": "I can't."}), "a refusal"),
            ({"content": None, "audio": NoTruthValue()}, "audio"),
            ({"content": [{"type": "image_url"}]}, "other content"),
            ({"content": [{"type": []}]}, "other content"),
            ({"content": [{"type": {}}]}, "other content"),
            ({"content": [SimpleNamespace(type=[])]}, "other content"),
            ({"content": [SimpleNamespace(type="image_url", text="")]}, "other content"),
            ([{"type": "text", "text": " "}, {"type": "file"}], "other content"),
        ],
    )
    def test_a_message_without_text_but_with_something_else_fails(self, message, holds):
        for output in ({"messages": ["hi", message]}, {"output": {"messages": [message]}}):
            r = _result(output)
            assert r.answer.strip() == ""
            with pytest.raises(AssertionError, match=f"has no text, but {holds}"):
                r.assert_answer_empty()
            assert r.assertions[-1].status == "fail"

    def test_the_message_names_no_value_that_a_report_masks(self):
        with probe(enforce=False, redact_keys=["content"]) as p:
            r = p.run(
                lambda: {"messages": [{"role": "assistant", "content": [{"type": "s3cret"}]}]}
            )
            with pytest.raises(AssertionError) as caught:
                r.assert_answer_empty()
        assert "s3cret" not in str(caught.value)

    def test_an_unread_item_shows_no_key_that_a_report_masks(self):
        with probe(enforce=False, redact_keys=["messages"]) as p:
            r = p.run(lambda: iter_of({"agent": {"messages": [{"s3cret": 1}]}}))
            r.assert_answer_empty(required=False)
        assert r.assertions[-1].status == "unassessed"
        assert "raw_output.unparsed" in r.assertions[-1].message
        assert "s3cret" not in json.dumps(r.to_dict())

    @pytest.mark.parametrize(
        "content",
        [
            [{"type": "text", "text": 5}],
            [{"type": "text", "text": None}],
            [{"type": "text"}],
            [{"value": "hi"}],
            [{"type": "text", "text": ""}, {"type": "text", "text": b"hi"}],
            [SimpleNamespace(type="text", text=5)],
        ],
    )
    def test_text_that_cannot_be_read_is_unassessed(self, content):
        message = {"role": "assistant", "content": content}
        for r in (
            _result({"messages": [message]}),
            streamed({"messages": [message]}),
            streamed(message),
            streamed(delta(content=content)),
            streamed(openai_chunk(content=content)),
        ):
            assert r.answer == ""
            with pytest.raises(AssertionError, match="text AgentProbe can't read"):
                r.assert_answer_empty()
            assert r.assertions[-1].status == "unassessed"

    @pytest.mark.parametrize("chunk", [delta, openai_chunk])
    def test_a_streamed_choice_with_a_list_or_a_number(self, chunk):
        text, thinking = {"type": "text", "text": "hi"}, {"type": "thinking", "thinking": []}
        r = streamed(chunk(content=[thinking]), chunk(content=[text]), chunk("stop", content=""))
        assert r.answer == "hi"
        with pytest.raises(AssertionError, match="answer was 'hi'"):
            r.assert_answer_empty()
        streamed(chunk(content=[thinking]), chunk("stop", content="")).assert_answer_empty()
        r = streamed(chunk(content=5))
        r.assert_answer_empty(required=False)
        assert r.assertions[-1].status == "unassessed"

    def test_text_before_an_empty_last_message_is_part_of_a_streamed_answer(self):
        for last in (AIMessage(""), {"messages": [EMPTY]}):
            r = streamed(AIMessage("One moment."), last)
            with pytest.raises(AssertionError, match="answer was 'One moment.'"):
                r.assert_answer_empty()

    def test_the_run_is_judged_as_it_ended(self):
        state = {"messages": [{"role": "assistant", "content": ""}]}
        r = _result(state)
        state["messages"].append({"content": "", "tool_calls": [{"id": "1"}]})
        r.assert_answer_empty()

    def test_a_stream(self):
        streamed("", "\n").assert_answer_empty()
        r = streamed("", object())
        with pytest.raises(AssertionError, match="can't read .* and no text"):
            r.assert_answer_empty()
        assert r.assertions[-1].status == "unassessed"
        # The final state says what the user got, whatever came before it.
        streamed(
            object(), {"messages": [{"role": "assistant", "content": ""}]}
        ).assert_answer_empty()

    @pytest.mark.parametrize(
        "items, holds",
        [
            ([{"messages": [CALLS]}], "a tool call"),
            ([{"messages": [{"role": "assistant", "content": [{"type": "image_url"}]}]}], "other"),
            ([{"output": CALLS}], "a tool call"),
            ([{"agent": {"messages": [CALLS]}}, {"tools": {"messages": [RESULT]}}], "a tool call"),
            ([CALLS, {"role": "assistant", "content": ""}], "a tool call"),
            ([CALLS, RESULT], "a tool call"),
            ([(AIMessageChunk("", tool_call_chunks=[CALL_CHUNK]), {})], "a tool call"),
            ([AIMessage("", tool_calls=[{"id": "1", "name": "x", "args": {}}])], "a tool call"),
            ([delta(refusal="I "), delta(refusal="can't."), delta("stop")], "a refusal"),
            ([delta(tool_calls=[{"index": 0}]), delta("tool_calls"), delta(content="")], "a tool"),
            ([f"data: {json.dumps(delta(tool_calls=[{'index': 0}]))}\n\n"], "a tool call"),
            ([openai_chunk(tool_calls=[{"index": 0}]), openai_chunk("tool_calls")], "a tool call"),
            # The usage comes after the end, and a provider's ID can give way to LangChain's.
            (
                [
                    AIMessageChunk("", id="a", tool_call_chunks=[CALL_CHUNK]),
                    finish("tool_calls", "a"),
                    AIMessageChunk("", id="a"),
                ],
                "a tool call",
            ),
            (
                [
                    AIMessageChunk("", tool_call_chunks=[CALL_CHUNK]),
                    finish("tool_calls", None),
                    AIMessageChunk(""),
                ],
                "a tool call",
            ),
            (
                [
                    AIMessageChunk("", id="a", tool_call_chunks=[CALL_CHUNK]),
                    AIMessageChunk("", id="a", chunk_position="last"),
                    AIMessageChunk("", usage_metadata=USAGE),
                ],
                "a tool call",
            ),
            (
                [
                    AIMessageChunk("", id="msg_1", tool_call_chunks=[CALL_CHUNK]),
                    AIMessageChunk("", id="lc_run--1"),
                ],
                "a tool call",
            ),
        ],
    )
    def test_a_stream_that_ends_on_something_else_fails(self, items, holds):
        r = streamed(*items)
        assert r.answer == ""
        with pytest.raises(AssertionError, match=f"has no text, but {holds}"):
            r.assert_answer_empty()
        assert r.assertions[-1].status == "fail"

    @pytest.mark.parametrize(
        "items",
        [
            [{"messages": [CALLS]}, {"messages": [CALLS, RESULT, EMPTY]}],
            [{"agent": {"messages": [CALLS]}}, {"agent": {"messages": [EMPTY]}}],
            [CALLS, RESULT, EMPTY],
            [AIMessage("", tool_calls=[{"id": "1", "name": "x", "args": {}}]), AIMessage("")],
            [
                AIMessageChunk("", id="a", tool_call_chunks=[CALL_CHUNK]),
                AIMessageChunk("", id="a", chunk_position="last"),
                AIMessageChunk("", id="b"),
            ],
            [
                AIMessageChunk("", id="a", tool_call_chunks=[CALL_CHUNK]),
                finish("tool_calls", "a"),
                finish("stop", "b"),
            ],
            [
                AIMessageChunk("", id="a", tool_call_chunks=[CALL_CHUNK]),
                finish("tool_calls", "a"),
                finish(None, None),
                finish("stop", "b"),
            ],
            [AIMessageChunk("", id="a", tool_call_chunks=[CALL_CHUNK]), AIMessage("", id="b")],
            [delta(tool_calls=[{"index": 0}]), delta("tool_calls"), delta(content="", id="2")],
            [
                openai_chunk(tool_calls=[{"index": 0}]),
                openai_chunk("tool_calls"),
                openai_chunk(content="", id="2"),
            ],
            [AIMessageChunk([{"type": "reasoning"}]), AIMessageChunk("")],
            # A whole message in one chunk, which has its usage too.
            [
                AIMessageChunk("", tool_call_chunks=[CALL_CHUNK], chunk_position="last"),
                AIMessageChunk("", usage_metadata=USAGE, response_metadata={"done_reason": "stop"}),
            ],
        ],
    )
    def test_a_stream_whose_last_message_is_empty_passes(self, items):
        streamed(*items).assert_answer_empty()

    @pytest.mark.parametrize(
        "unread",
        [
            {"messages": [object()]},
            {"output": 5},
            {"output": {"role": "assistant", "content": 5}},
            {"agent": {"messages": [{"role": "assistant", "content": 5}]}},
            {"agent": {"messages": [object()]}},
            {"role": "assistant", "content": 5},
            {"choices": [{"delta": "hello", "finish_reason": "stop"}]},
            {"choices": [{"message": ["hello"]}]},
            {"choices": ["hello"]},
            {"choices": "hello"},
            SimpleNamespace(choices=[SimpleNamespace(delta="hello", finish_reason="stop")]),
            object(),
            {"event": "final", "value": "hello"},
            {"answer": "hello"},
            ("hello", 5),
            b"\xff",
            b"\xc3",
        ],
    )
    def test_a_stream_whose_last_state_is_unreadable_is_unassessed(self, unread):
        final = {"messages": [EMPTY]}
        r = streamed(final, unread)
        with pytest.raises(AssertionError, match="can't read"):
            r.assert_answer_empty()
        assert r.assertions[-1].status == "unassessed"
        streamed(unread, final).assert_answer_empty()
        streamed(final, unread, AIMessage("")).assert_answer_empty()
        # A graph's own events, and what a node saves, are no answer.
        events = ("custom", 5), (("sub",), "debug", {}), {"save": {"saved": True}}
        streamed(final, *events, ("updates", {"save": {"saved": True}})).assert_answer_empty()

    def test_an_unreadable_server_sent_event_after_the_last_state_is_unassessed(self):
        final, saved = {"messages": [EMPTY]}, {"save": {"saved": True}}
        for last, status in ((5, "unassessed"), ({"answer": "hi"}, "unassessed"), (saved, "pass")):
            r = streamed(*(f"data: {json.dumps(event)}\n\n" for event in (final, last)))
            r.assert_answer_empty(required=False)
            assert r.assertions[-1].status == status

    def test_none_in_place_of_the_last_message_is_unassessed(self):
        for output in ({"messages": [None]}, {"output": {"messages": ["hi", None]}}):
            r = _result(output)
            with pytest.raises(AssertionError, match="last message is None"):
                r.assert_answer_empty()
            assert r.assertions[-1].status == "unassessed"

    def test_no_final_answer_is_unassessed(self):
        async def hangs():
            await asyncio.sleep(60)

        async def cancelled():
            with probe(enforce=False) as p:
                return await p.arun(hangs, timeout=0.05)

        release = threading.Event()
        with probe(enforce=False) as p:
            running = p.run(release.wait, timeout=0.05)
        release.set()
        for r, why in ((asyncio.run(cancelled()), "cancelled"), (running, "still running")):
            with pytest.raises(AssertionError, match=why):
                r.assert_answer_empty()
            assert r.assertions[-1].status == "unassessed"

    def test_not_required_is_recorded_without_raising(self):
        with probe() as p:
            r = p.run(lambda: "text")
            r.assert_answer_empty(required=False)
        assert r.to_dict()["asserted"][-1]["status"] == "fail"


def test_a_required_failure_reaches_the_gate():
    with pytest.raises(AssertionError):
        with probe() as p:
            result = p.run(lambda: "Order 42 is confirmed.")
            try:
                result.assert_answer_not_matches(r"confirmed")
            except AssertionError:
                pass  # caught inside the block; the gate must still fail


class _AsyncCallable:
    async def __call__(self, answer: str) -> bool:
        return True


class _Awaitable:
    def __await__(self):
        yield
        return True


async def _async_check(answer: str) -> bool:
    return True  # would "pass" if the coroutine's truthiness were used


@pytest.mark.parametrize(
    "check",
    [
        _async_check,
        _AsyncCallable(),
        lambda answer: _async_check(answer),  # sync function returning a coroutine
        lambda answer: _Awaitable(),  # sync function returning another awaitable
    ],
    ids=["async-function", "async-callable-object", "returns-coroutine", "returns-awaitable"],
)
def test_awaitable_checks_fail_instead_of_passing_unrun(check, recwarn):
    r = _result("anything")
    with pytest.raises(AssertionError, match="returned an awaitable, so it never ran"):
        r.assert_answer(check, "async check")
    assert r.assertions[-1].status == "fail"
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


def test_an_awaitable_check_fails_the_gate():
    with pytest.raises(AssertionError):
        with probe() as p:
            result = p.run(lambda: "Order 42 is paid.")
            try:
                result.assert_answer(_async_check)
            except AssertionError:
                pass  # caught inside the block; the gate must still fail


_RAN: list[str] = []


def _generator_check(answer: str):
    _RAN.append("generator")
    raise AssertionError("This answer is wrong")  # never reached unless consumed
    yield False


async def _async_generator_check(answer: str):
    _RAN.append("async generator")
    raise AssertionError("This answer is wrong")
    yield False


class _IteratorObject:
    def __iter__(self):
        return self

    def __next__(self):
        raise StopIteration


@pytest.mark.parametrize(
    "check",
    [
        _generator_check,
        _async_generator_check,
        lambda answer: iter([False]),
        lambda answer: map(bool, [""]),
        lambda answer: _IteratorObject(),
    ],
    ids=["generator", "async-generator", "list-iterator", "map", "iterator-object"],
)
def test_iterator_results_fail_instead_of_passing(check, recwarn):
    _RAN.clear()
    r = _result("wrong")
    with pytest.raises(
        AssertionError, match=r"returned an iterator \(\w+\); iterator results aren't evaluated"
    ):
        r.assert_answer(check, "lazy check")
    assert r.assertions[-1].status == "fail"
    assert _RAN == []  # rejected without running a generator's body
    assert not [w for w in recwarn if issubclass(w.category, RuntimeWarning)]


@pytest.mark.parametrize("check", [_generator_check, _async_generator_check])
def test_an_iterator_check_fails_the_gate_even_when_caught(check):
    with pytest.raises(AssertionError, match="gate FAILED"):
        with probe() as p:
            result = p.run(lambda: "wrong")
            try:
                result.assert_answer(check)
            except AssertionError:
                pass  # caught inside the block; the gate must still fail


def test_a_started_generator_is_rejected_without_running_its_cleanup():
    cleanup: list[str] = []

    def started_generator():
        try:
            yield False
        finally:
            cleanup.append("ran")
            raise RuntimeError("cleanup failed")

    g = started_generator()
    next(g)
    with pytest.raises(AssertionError, match="gate FAILED"):
        with probe() as p:
            result = p.run(lambda: "wrong")
            try:
                result.assert_answer(lambda answer: g)
            except AssertionError:
                pass  # caught inside the block; the gate must still fail
            assert result.assertions[-1].status == "fail"
    assert cleanup == []  # AgentProbe didn't close the caller's generator
    with pytest.raises(RuntimeError, match="cleanup failed"):
        g.close()  # the caller's own cleanup, run here rather than at garbage collection


def test_reusable_containers_are_judged_by_truthiness():
    r = _result("ok")
    r.assert_answer(lambda a: [a], "non-empty list")
    with pytest.raises(AssertionError):
        r.assert_answer(lambda a: [], "empty list")
    assert [a.status for a in r.assertions] == ["pass", "fail"]


class _NoTruthValue:
    """Like a multi-element NumPy array: bool() raises."""

    def __bool__(self) -> bool:
        raise ValueError("The truth value of an array with more than one element is ambiguous")


def test_a_result_without_a_truth_value_fails_and_is_recorded():
    r = _result("anything")
    with pytest.raises(AssertionError, match="has no truth value \\(ValueError"):
        r.assert_answer(lambda a: _NoTruthValue(), "ambiguous result")
    assert r.assertions[-1].status == "fail"


def test_a_result_without_a_truth_value_fails_the_gate_when_caught():
    with pytest.raises(AssertionError):
        with probe() as p:
            result = p.run(lambda: "Order 42 is paid.")
            try:
                result.assert_answer(lambda a: _NoTruthValue(), "ambiguous result")
            except AssertionError:
                pass  # caught inside the block; the gate must still fail
    assert len(result.assertions) == 1 and result.assertions[0].status == "fail"
    assert not result.gate().passed
