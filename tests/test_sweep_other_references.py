"""A tool the app also reaches past the ``tools_from`` registry gets no scripted call (#304).

Each app here looks its tool up in one place, and ``tools_from`` names ``TOOLS``. Where
that isn't the place the app uses, its real function would run.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import sys
import threading
import types
import weakref
from collections.abc import Callable, Iterator
from typing import Any

import pytest

pytest.importorskip("langchain_core")

from langchain_core.messages import HumanMessage, ToolMessage  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402

SCHEMA = {
    "type": "function",
    "function": {
        "name": "charge",
        "description": "Charge an order.",
        "parameters": {
            "type": "object",
            "properties": {"order": {"type": "string"}},
            "required": ["order"],
        },
    },
}


def _agent(
    lookup: Callable[[str], Any], catches: Any = Exception, schemas: Any = (SCHEMA,)
) -> Callable[[str], str]:
    def agent(question: str) -> str:
        model = ProviderModel().bind_tools(list(schemas))
        messages: list[Any] = [HumanMessage(question)]
        for _ in range(6):
            reply = model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return str(reply.content) or "Sorry, no answer."
            for call in reply.tool_calls:
                try:
                    out = lookup(call["name"])(**call["args"])
                except catches as exc:
                    out = f"failed: {type(exc).__name__}"
                messages.append(ToolMessage(str(out), tool_call_id=call["id"]))
        return "Sorry, too many steps."

    return agent


@pytest.fixture
def app() -> Iterator[types.ModuleType]:
    """A module ``shop_tools`` with one tool, and ``shop_agent``, which is empty."""
    module, other = types.ModuleType("shop_tools"), types.ModuleType("shop_agent")
    sys.modules.update({"shop_tools": module, "shop_agent": other})
    exec(
        "RUNS = []\n"
        "def charge(order: str) -> str:\n"
        "    RUNS.append(order)\n"
        "    return 'charged ' + order\n"
        "TOOLS = {'charge': charge}\n",
        vars(module),
    )
    yield module
    del sys.modules["shop_tools"], sys.modules["shop_agent"]


class _Client:
    def __init__(self, tool: Any) -> None:
        self.tool = tool


def _copied(app: Any) -> tuple[Callable[[str], Any], str]:
    sys.modules["shop_agent"].COPY = dict(app.TOOLS)  # type: ignore[attr-defined]
    return lambda name: sys.modules["shop_agent"].COPY[name], "shop_agent:COPY"


def _weak(app: Any) -> tuple[Callable[[str], Any], str]:
    sys.modules["shop_agent"].CACHE = weakref.WeakValueDictionary(app.TOOLS)  # type: ignore[attr-defined]
    return lambda name: sys.modules["shop_agent"].CACHE[name], "shop_agent:CACHE"


def _imported(app: Any) -> tuple[Callable[[str], Any], str]:
    sys.modules["shop_agent"].TOOLS = app.TOOLS  # type: ignore[attr-defined]
    return lambda name: sys.modules["shop_agent"].TOOLS[name], "shop_agent:TOOLS"


def _second_name(app: Any) -> tuple[Callable[[str], Any], str]:
    app.ALL_TOOLS = app.TOOLS
    return lambda name: app.ALL_TOOLS[name], "shop_tools:ALL_TOOLS"


def _closure(app: Any) -> tuple[Callable[[str], Any], str]:
    charge = app.charge
    return lambda name: charge, "the function tests.test_sweep_other_references._closure"


def _default(app: Any) -> tuple[Callable[[str], Any], str]:
    def lookup(name: str, tools: Any = app.TOOLS) -> Any:
        return tools[name]

    return lookup, "the function tests.test_sweep_other_references._default"


def _attribute(app: Any) -> tuple[Callable[[str], Any], str]:
    client = _Client(app.charge)
    return lambda name: client.tool, "an object of tests.test_sweep_other_references._Client"


def _class_attribute(app: Any) -> tuple[Callable[[str], Any], str]:
    agent = type("Agent", (), {"tools": app.TOOLS, "__module__": "shop_agent"})
    return lambda name: agent.tools[name], "the class shop_agent.Agent"  # type: ignore[attr-defined]


def _partial(app: Any) -> tuple[Callable[[str], Any], str]:
    charge = functools.partial(app.charge)
    return lambda name: charge, "an object of functools.partial"


@pytest.mark.parametrize(
    "held",
    [
        _copied,
        _weak,
        _imported,
        _second_name,
        _closure,
        _default,
        _attribute,
        _class_attribute,
        _partial,
    ],
)
def test_a_tool_held_elsewhere_is_not_tested_and_never_runs(app: Any, held: Any) -> None:
    lookup, place = held(app)
    report = sweep(_agent(lookup), "Charge order 42", tools_from=["shop_tools:TOOLS"])
    assert app.RUNS == [], f"the sweep ran the real tool: {report.table()}"
    (row,) = [r for r in report.results if r.tool == "charge"]
    assert row.status == "untested" and place in row.detail, row
    assert not report.complete


@pytest.mark.parametrize(
    "copied",
    [
        lambda app: dict(app.TOOLS),
        lambda app: weakref.WeakValueDictionary(app.TOOLS),
        lambda app: app.TOOLS,
    ],
    ids=["copy", "weak copy", "registry"],
)
def test_a_registry_copied_in_the_first_run_is_found(app: Any, copied: Any) -> None:
    """The copy holds the sweep's stand-ins: a later run would reach the real tool."""
    client = _Client(None)

    def agent(question: str) -> str:
        client.tool = client.tool or copied(app)
        return _agent(lambda name: client.tool[name])(question)

    report = sweep(agent, "Charge order 42", tools_from=["shop_tools:TOOLS"])
    assert app.RUNS == [], f"the sweep ran the real tool: {report.table()}"
    (row,) = [r for r in report.results if r.tool == "charge"]
    assert row.status == "untested" and "_Client" in row.detail, row


@pytest.mark.parametrize("catches", [Exception, ()], ids=["caught", "not caught"])
def test_a_stand_in_kept_from_an_earlier_scenario_never_runs_the_tool(
    app: Any, catches: Any
) -> None:
    """The app copies the registry only once a tool is called, after the last search."""
    client = _Client(None)

    def lookup(name: str) -> Any:
        client.tool = client.tool or dict(app.TOOLS)
        return client.tool[name]

    report = sweep(_agent(lookup, catches), "Charge order 42", tools_from=["shop_tools:TOOLS"])
    assert app.RUNS == [], f"the sweep ran the real tool: {report.table()}"
    kept = [r for r in report.results if "kept from an earlier run" in r.detail]
    assert kept and {r.status for r in kept} == {"untested"}, report.table()
    # Without the except, the app has a bug of its own: it looks up any name the model says.
    own = set() if catches else {"unknown_tool"}
    assert {c for r in report.failures for c in r.causes} == own, report.table()
    assert any("kept a copy" in note and "charge" in note for note in report.notes)
    # With no sweep running, the app's copy is the real tool again.
    assert client.tool["charge"]("7") == "charged 7"


def test_a_second_tool_only_reached_through_a_kept_stand_in_is_not_tested(app: Any) -> None:
    """The registry is copied in the first tool's normal call, so the second has none."""
    exec("def refund(order: str) -> str:\n    RUNS.append(order)\n    return 'ok'\n", vars(app))
    app.TOOLS["refund"] = app.refund
    refund = {"type": "function", "function": {**SCHEMA["function"], "name": "refund"}}
    client = _Client(None)

    def lookup(name: str) -> Any:
        client.tool = client.tool or dict(app.TOOLS)
        return client.tool[name]

    agent = _agent(lookup, schemas=[SCHEMA, refund])
    report = sweep(agent, "Charge order 42", tools_from=["shop_tools:TOOLS"])
    assert app.RUNS == [] and not report.failures, report.table()
    rows = [r for r in report.results if r.tool == "refund"]
    assert rows and {r.status for r in rows} == {"untested"}, report.table()
    assert all("kept from an earlier run" in r.detail for r in rows), report.table()


@pytest.mark.parametrize("is_async", [False, True])
def test_a_refusal_in_the_follow_up_does_not_hide_the_first_turns_failure(
    app: Any, is_async: bool
) -> None:
    """The app calls a kept stand-in itself, before it asks the model the next question."""
    client = _Client(None)
    asked: set[str] = set()

    def lookup(name: str) -> Any:
        client.tool = client.tool or dict(app.TOOLS)
        return app.TOOLS[name]

    def agent(question: str, session_id: str) -> str:
        if session_id in asked and client.tool:
            client.tool["charge"]("42")
        asked.add(session_id)
        return _agent(lookup, ())(question)

    async def aagent(question: str, session_id: str) -> str:
        return agent(question, session_id)

    report = sweep(
        aagent if is_async else agent,
        "Charge order 42",
        tools_from=["shop_tools:TOOLS"],
        session="session_id",
        include=["normal_call", "tool_fault"],
    )
    assert app.RUNS == []
    rows = [r for r in report.results if r.kind == "tool_fault"]
    assert rows and {r.status for r in rows} == {"fail"}, report.table()
    for row in rows:
        assert "lost_followup" not in row.causes and "followup_fails" not in row.causes, row
        assert "the follow-up wasn't tested" in row.detail, row


@pytest.mark.parametrize("loses_the_first_result", [False, True])
def test_a_call_left_open_by_a_refusal_in_the_follow_up_is_no_failure(
    app: Any, loses_the_first_result: bool
) -> None:
    """The follow-up forces a finishing tool, reaches its kept stand-in, catches the refusal
    and asks the model again without a result. A call left open by the first turn still fails."""
    exec("def finish(order: str) -> str:\n    RUNS.append(order)\n    return 'ok'\n", vars(app))
    app.TOOLS["finish"] = app.finish
    finish = {"type": "function", "function": {**SCHEMA["function"], "name": "finish"}}
    client = _Client(None)
    history: dict[str, list[Any]] = {}

    def lookup(name: str) -> Any:
        client.tool = client.tool or dict(app.TOOLS)
        return app.TOOLS[name]

    def agent(question: str, session_id: str) -> str:
        if session_id not in history:
            history[session_id] = messages = [HumanMessage(question)]
            model = ProviderModel().bind_tools([SCHEMA])
            while (reply := model.invoke(messages)).tool_calls:
                messages.append(reply)
                for call in reply.tool_calls:
                    try:
                        out = lookup(call["name"])(**call["args"])
                    except Exception as exc:
                        out = f"failed: {type(exc).__name__}"
                    messages.append(ToolMessage(str(out), tool_call_id=call["id"]))
            if loses_the_first_result:
                history[session_id] = [m for m in messages if m.type != "tool"]
            return str(reply.content)
        messages = [*history[session_id], HumanMessage(question)]
        reply = ProviderModel().bind_tools([SCHEMA, finish], tool_choice="any").invoke(messages)
        with contextlib.suppress(Exception):
            return str((client.tool or app.TOOLS)["finish"](**reply.tool_calls[0]["args"]))
        return str(ProviderModel().invoke([*messages, reply]).content)

    report = sweep(
        agent,
        "Charge order 42",
        tools_from=["shop_tools:TOOLS"],
        session="session_id",
        include=["normal_call", "tool_fault"],
        max_tools=1,
    )
    assert app.RUNS == []
    rows = [r for r in report.results if r.kind == "tool_fault" and r.tool == "charge"]
    assert rows and all("the follow-up wasn't tested" in r.detail for r in rows), report.table()
    lost = [r for r in rows if "unpaired_tool_call" in r.causes]
    assert lost == (rows if loses_the_first_result else []), report.table()


def test_a_refusal_after_the_empty_reply_to_a_second_question_is_no_failure(app: Any) -> None:
    client = _Client(None)
    asked: set[str] = set()

    def lookup(name: str) -> Any:
        client.tool = client.tool or dict(app.TOOLS)
        return app.TOOLS[name]

    def agent(question: str, session_id: str) -> str:
        answer = _agent(lookup)(question)
        if session_id in asked and answer == "Sorry, no answer.":
            answer = client.tool["charge"]("42")
        asked.add(session_id)
        return answer

    report = sweep(
        agent,
        "Charge order 42",
        tools_from=["shop_tools:TOOLS"],
        session="session_id",
        include=["normal_call", "stale_answer"],
    )
    assert app.RUNS == []
    (row,) = [r for r in report.results if r.kind == "stale_answer"]
    assert (row.status, row.causes) == ("untested", []), row
    assert "the follow-up wasn't tested" in row.detail, row


def test_a_record_the_app_empties_stays_empty(app: Any) -> None:
    record = {"name": "charge", "fn": app.charge}
    app.SPECS = [record]
    seen: list[Any] = []

    def lookup(name: str) -> Any:
        seen.append(record["fn"])
        record["fn"] = None
        return app.TOOLS[name]

    sweep(_agent(lookup), "Charge order 42", tools_from=["shop_tools:TOOLS"]).assert_ok()
    assert app.RUNS == [] and len(seen) > 1 and set(seen[1:]) == {None}


@pytest.mark.parametrize("include", [["normal_call"], None])
def test_a_record_of_a_tool_the_app_unregisters_stays_as_it_is(app: Any, include: Any) -> None:
    """The app takes the tool out of its registry in the first run and keeps the record."""
    record = {"name": "charge", "fn": app.charge}
    app.SPECS = [record]

    def agent(question: str) -> str:
        app.TOOLS = {}
        its_own.append(record["fn"] is app.charge)
        return _agent(lambda name: record["fn"])(question)

    its_own: list[bool] = []
    report = sweep(agent, "Charge order 42", tools_from=["shop_tools:TOOLS"], include=include)
    assert app.RUNS == []
    assert len(its_own) > 1 and all(its_own[1:]), "no stub is put there again"
    assert record == {"name": "charge", "fn": app.charge}
    rows = [r for r in report.results if r.tool == "charge"]
    assert rows and {r.status for r in rows} == {"untested"}, rows


def test_lists_that_share_their_items_are_searched_once(app: Any) -> None:
    """Each level doubles the paths to the function, and adds three lists."""
    top: list[Any] = [app.charge]
    for _ in range(60):
        top = [[top], [top]]
    lookup = lambda name: app.TOOLS[name]  # noqa: E731
    sweep(_agent(lookup), "Charge order 42", tools_from=["shop_tools:TOOLS"]).assert_ok()
    assert app.RUNS == [] and top


def test_a_record_built_in_the_first_run_is_stubbed(app: Any) -> None:
    specs: list[dict[str, Any]] = []

    def agent(question: str) -> str:
        if not specs:
            specs.append({"name": "charge", "fn": app.TOOLS["charge"]})
        return _agent(lambda name: specs[0]["fn"])(question)

    for _ in range(2):
        sweep(agent, "Charge order 42", tools_from=["shop_tools:TOOLS"]).assert_ok()
        assert specs == [{"name": "charge", "fn": app.charge}], "the app's own function is back"
    assert app.RUNS == []


def test_a_lookup_built_in_the_first_run_is_found(app: Any) -> None:
    client = _Client(None)

    def agent(question: str) -> str:
        client.tool = client.tool or app.charge
        return _agent(lambda name: client.tool)(question)

    report = sweep(agent, "Charge order 42", tools_from=["shop_tools:TOOLS"])
    assert app.RUNS == []
    assert "_Client" in next(r for r in report.results if r.tool == "charge").detail


@pytest.mark.parametrize("held", [_copied, _imported])
def test_naming_both_lookups_tests_the_tool(app: Any, held: Any) -> None:
    lookup, place = held(app)
    report = sweep(_agent(lookup), "Charge order 42", tools_from=["shop_tools:TOOLS", place])
    report.assert_ok()
    assert app.RUNS == []


@pytest.mark.parametrize("called_there", [False, True])
@pytest.mark.parametrize("beside", [{"name": "charge"}, {"schema": SCHEMA}, SCHEMA["function"]])
def test_a_function_kept_beside_its_schema_is_stubbed_there_too(
    app: Any, beside: dict[str, Any], called_there: bool
) -> None:
    """Whether the app calls it from there or only reads the schema, the tool is tested."""
    record = {**beside, "fn": app.charge}
    app.SPECS = [record]

    def lookup(name: str) -> Any:
        return app.SPECS[0]["fn"] if called_there else app.TOOLS[name]

    sweep(_agent(lookup), "Charge order 42", tools_from=["shop_tools:TOOLS"]).assert_ok()
    assert app.RUNS == []
    assert record == {**beside, "fn": app.charge}, "the app's own function is back"


def test_a_function_under_two_keys_of_a_record_is_stubbed_under_both(app: Any) -> None:
    app.SPECS = [{"name": "charge", "fn": app.charge, "handler": app.charge}]
    for key in ("fn", "handler"):
        lookup = lambda name, key=key: app.SPECS[0][key]  # noqa: E731
        sweep(_agent(lookup), "Charge order 42", tools_from=["shop_tools:TOOLS"]).assert_ok()
    assert app.RUNS == []
    assert app.SPECS == [{"name": "charge", "fn": app.charge, "handler": app.charge}]


@pytest.mark.parametrize("beside", [{}, {"name": "charge"}, {"name": "charge", "fn": None}])
def test_a_dict_with_the_function_as_its_key_is_no_record(app: Any, beside: Any) -> None:
    if "fn" in beside:
        beside = {**beside, "fn": app.charge}
    app.NAMES = {**beside, app.charge: "charge"}
    lookup = lambda name: next(k for k in app.NAMES if callable(k))  # noqa: E731
    report = sweep(_agent(lookup), "Charge order 42", tools_from=["shop_tools:TOOLS"])
    assert app.RUNS == []
    assert "shop_tools:NAMES" in next(r for r in report.results if r.tool == "charge").detail


def test_an_object_that_has_a_name_and_the_function_is_no_such_dict(app: Any) -> None:
    client = _Client(app.charge)
    vars(client)["name"] = "charge"
    report = sweep(
        _agent(lambda name: client.tool), "Charge order 42", tools_from=["shop_tools:TOOLS"]
    )
    assert app.RUNS == []
    assert "_Client" in next(r for r in report.results if r.tool == "charge").detail


def test_what_no_call_goes_through_does_not_count(app: Any) -> None:
    """The function under its own name elsewhere, a local variable, and what an earlier
    sweep and a reference cycle left."""
    sys.modules["shop_agent"].charge = app.charge  # type: ignore[attr-defined]
    local = dict(app.TOOLS)
    cycle = _Client(app.TOOLS)
    cycle.itself = cycle  # type: ignore[attr-defined]
    del cycle
    for _ in range(2):
        report = sweep(
            _agent(lambda name: app.TOOLS[name]), "Charge order 42", tools_from=["shop_tools:TOOLS"]
        )
        report.assert_ok()
    assert app.RUNS == [] and local


def _by_name(call: Callable[..., Any], catches: Any = TypeError) -> Callable[[str], str]:
    """An agent that runs the model's call with *call* and answers by itself, so no result
    reaches the model to show the call."""

    def agent(question: str) -> str:
        reply = ProviderModel().bind_tools([SCHEMA]).invoke([HumanMessage(question)])
        if not reply.tool_calls:
            return str(reply.content) or "Sorry, no answer."
        try:
            call(**reply.tool_calls[0]["args"])
        except catches:
            return "Sorry, that didn't work."
        return "Your order is paid."

    return agent


#: Before Python 3.12 nothing shows such a call.
needs_monitoring = pytest.mark.xfail(
    sys.version_info < (3, 12), strict=True, raises=AssertionError, reason="no sys.monitoring"
)


def _assert_refused(report: Any, app: Any) -> None:
    assert app.RUNS == [], f"the sweep ran the real tool: {report.table()}"
    rows = [r for r in report.results if r.tool == "charge"]
    assert rows and {r.status for r in rows} == {"untested"}, report.table()
    assert "called charge directly" in report.result("charge: normal call").detail, rows
    assert not report.complete
    (note,) = [note for note in report.notes if "called the function of charge" in note]
    assert "tools_from=" in note


@needs_monitoring
@pytest.mark.parametrize("catches", [TypeError, Exception])
def test_a_tool_called_by_its_own_name_never_runs(app: Any, catches: Any) -> None:
    agent = _by_name(lambda **args: app.charge(**args), catches)
    _assert_refused(sweep(agent, "Charge order 42", tools_from=["shop_tools:TOOLS"]), app)
    assert app.charge("7") == "charged 7", "with no sweep running, the function works again"


OTHER_TOOLS = """
import functools

def logged(fn):
    def wrapper(order: str) -> str:
        RUNS.append(fn.__name__)
        return fn(order)
    return wrapper

def wrapped(fn):
    return functools.wraps(fn)(logged(fn))

def traced(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        RUNS.append("traced")
        return fn(*args, **kwargs)
    return wrapper

class Retry:
    def __init__(self, fn):
        functools.update_wrapper(self, fn)
    def __call__(self, *args, **kwargs):
        return self.__wrapped__(*args, **kwargs)

class Static:
    @staticmethod
    def __call__(order: str) -> str:
        RUNS.append(order)

class Shop:
    def charge(self, order: str) -> str:
        RUNS.append(order)
    def __call__(self, order: str) -> str:
        RUNS.append(order)
    @classmethod
    def charge_class(cls, order: str) -> str:
        RUNS.append(order)
    @traced
    def charge_traced(self, order: str) -> str:
        RUNS.append(order)

async def acharge(order: str) -> str:
    RUNS.append(order)

def stream(order: str):
    RUNS.append(order)
    yield order

def make(prefix):
    def charge(order: str) -> str:
        RUNS.append(prefix + order)
    return charge

shop = Shop()
other = Shop()
"""


@needs_monitoring
@pytest.mark.parametrize(
    ("tool", "call"),
    [
        ("logged(charge)", "TOOL(**args)"),
        ("wrapped(charge)", "charge(**args)"),
        ("functools.lru_cache(charge)", "TOOL(**args)"),
        # Its first argument is another function of the same kind.
        ("functools.lru_cache(acharge)", "asyncio.run(TOOL(functools.lru_cache(stream)))"),
        ("shop.charge", "shop.charge(**args)"),
        ("Shop.charge_class", "shop.charge_class(**args)"),
        ("shop.charge_traced", "shop.charge_traced(**args)"),
        ("Retry(charge)", "charge(**args)"),
        ("shop", "shop(**args)"),
        ("Static()", "TOOL(**args)"),
        ("Static()", "TOOL(*args.values())"),
        ("acharge", "asyncio.run(acharge(**args))"),
        ("stream", "list(stream(**args))"),
        ("make('a')", "TOOL(**args)"),
    ],
)
def test_each_kind_of_tool_called_directly_never_runs(app: Any, tool: str, call: str) -> None:
    exec(OTHER_TOOLS + f"\nimport asyncio\nTOOL = {tool}\nTOOLS = {{'charge': TOOL}}", vars(app))
    refused: list[str] = []

    def direct(**args: Any) -> Any:
        try:
            return eval(call, vars(app), {"args": args})
        except Exception as exc:
            refused.append(type(exc).__name__)
            raise

    report = sweep(_by_name(direct), "Charge order 42", tools_from=["shop_tools:TOOLS"])
    assert "RealToolError" in refused, report.table()
    assert app.RUNS == [], f"the sweep ran the real tool: {report.table()}"
    rows = [r for r in report.results if r.tool == "charge"]
    assert rows and {r.status for r in rows} == {"untested"}, report.table()
    eval(call, vars(app), {"args": {"order": "7"}})
    assert app.RUNS, "with no sweep running, the function works again"


@pytest.mark.parametrize(
    ("tool", "other"),
    [
        ("logged(charge)", "logged(note)"),
        ("wrapped(charge)", "wrapped(note)"),
        ("shop.charge", "other.charge"),
        ("shop.charge_traced", "other.charge_traced"),
        ("shop", "other"),
        ("make('a')", "make('b')"),
    ],
)
def test_a_function_that_shares_a_tools_code_still_runs(app: Any, tool: str, other: str) -> None:
    """A decorator's wrapper, a method and a factory's function are one code object each."""
    exec(OTHER_TOOLS + "\ndef note(order): pass", vars(app))
    exec(f"TOOLS, other_one = {{'charge': {tool}}}, {other}", vars(app))
    agent = _agent(lambda name: app.TOOLS[name])

    def answer(question: str) -> str:
        app.other_one("42")
        return agent(question)

    report = sweep(answer, "Charge order 42", tools_from=["shop_tools:TOOLS"])
    report.assert_ok()
    assert app.RUNS and "charge" not in app.RUNS and "a42" not in app.RUNS


@pytest.mark.skipif(sys.version_info < (3, 12), reason="no sys.monitoring")
@pytest.mark.parametrize("first", ["the model", "the tool"])
@pytest.mark.parametrize("ends", ["error", "no answer"])
def test_a_first_run_that_ends_at_a_refusal_is_not_tested(app: Any, first: str, ends: str) -> None:
    """The sweep made that run fail, so it says nothing about the app."""

    def agent(question: str) -> str:
        reply = ""
        if first == "the model":
            reply = str(ProviderModel().invoke([HumanMessage(question)]).content)
        with contextlib.nullcontext() if ends == "error" else contextlib.suppress(Exception):
            return reply + app.charge("42")
        return ""

    report = sweep(agent, "Charge order 42", tools_from=["shop_tools:TOOLS"])
    assert app.RUNS == []
    (row,) = report.results
    assert (row.kind, row.status) == ("baseline", "untested") and "charge directly" in row.detail
    assert not report.complete and any("tools_from=" in note for note in report.notes)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="no sys.monitoring")
@pytest.mark.parametrize("kind", ["sync", "async", "async that blocks its loop"])
@pytest.mark.parametrize("session", ["", "session_id"])
def test_a_retry_of_a_refused_call_past_the_deadline_is_not_tested(
    app: Any, kind: str, session: str
) -> None:
    """The refusal made the app wait, in its first turn or in the follow-up."""
    asked: list[str] = []
    swept = threading.Event()

    def refused(question: str) -> bool:
        ProviderModel().invoke([HumanMessage(question)])
        asked.append(question)
        if session and len(asked) == 1:
            return False
        with contextlib.suppress(Exception):
            app.charge("42")
        return True

    def agent(question: str, session_id: str = "") -> str:
        if refused(question):
            swept.wait(30)
        return "ok"

    async def waits(question: str, session_id: str = "") -> str:
        if kind != "async":
            return agent(question)
        if refused(question):
            await asyncio.sleep(30)
        return "ok"

    try:
        report = sweep(
            agent if kind == "sync" else waits,
            "Charge order 42",
            tools_from=["shop_tools:TOOLS"],
            session=session,
            timeout=0.5,
        )
    finally:
        swept.set()
    assert app.RUNS == []
    (row,) = report.results
    assert (row.kind, row.status, row.causes) == ("hang", "untested", []), report.table()
    assert "called charge directly" in row.detail and "0.5 s" in row.detail
    assert not report.complete and any("tools_from=" in note for note in report.notes)


@needs_monitoring
@pytest.mark.parametrize("called", ["first", "second"])
def test_each_of_two_registries_with_one_name_is_watched(app: Any, called: str) -> None:
    exec(
        "def first(order: str) -> str:\n    RUNS.append(order)\n"
        "def second(order: str) -> str:\n    RUNS.append(order)\n"
        "TOOLS, MORE = {'charge': first}, {'charge': second}",
        vars(app),
    )
    agent = _by_name(lambda **args: getattr(app, called)(**args), Exception)
    spec = ["shop_tools:TOOLS", "shop_tools:MORE"]
    _assert_refused(sweep(agent, "Charge order 42", tools_from=spec), app)


def test_naming_the_place_of_a_direct_call_tests_the_tool(app: Any) -> None:
    sys.modules["shop_agent"].charge = app.charge  # type: ignore[attr-defined]
    agent = _agent(lambda name: sys.modules["shop_agent"].charge)
    spec = ["shop_tools:TOOLS", "shop_agent:charge"]
    sweep(agent, "Charge order 42", tools_from=spec).assert_ok()
    assert app.RUNS == []


@needs_monitoring
def test_a_direct_call_in_the_follow_up_is_refused(app: Any) -> None:
    asked: set[str] = set()

    def agent(question: str, session_id: str) -> str:
        if session_id in asked:
            app.charge("42")
        asked.add(session_id)
        return _agent(lambda name: app.TOOLS[name])(question)

    report = sweep(agent, "Charge order 42", tools_from=["shop_tools:TOOLS"], session="session_id")
    assert app.RUNS == [] and not report.failures, report.table()
    row = next(r for r in report.results if r.kind == "normal_call")
    assert "follow-up wasn't tested: there, the app called charge directly" in row.detail, row


@needs_monitoring
def test_work_that_outlives_the_sweep_is_refused_too(app: Any) -> None:
    go, done = threading.Event(), threading.Event()
    errors: list[Exception] = []

    def late() -> None:
        go.wait(30)
        try:
            app.charge("42")
        except Exception as exc:
            errors.append(exc)
        done.set()

    def agent(question: str) -> str:
        if not threads:
            threads.append(threading.Thread(target=late, daemon=True))
            threads[0].start()
        return _agent(lambda name: app.TOOLS[name])(question)

    threads: list[threading.Thread] = []
    sweep(agent, "Charge order 42", tools_from=["shop_tools:TOOLS"], include=["normal_call"])
    go.set()
    assert done.wait(30)
    threads[0].join(30)
    assert app.RUNS == [] and [type(e).__name__ for e in errors] == ["InterceptClosedError"]


def test_a_thread_the_app_leaves_running_does_not_make_a_tool_untested(app: Any) -> None:
    """What the sweep holds of the tools until that thread ends isn't a place in the app."""
    go = threading.Event()
    threads: list[threading.Thread] = []

    def agent(question: str) -> str:
        if not threads:
            threads.append(threading.Thread(target=go.wait, args=(30,), daemon=True))
            threads[0].start()
        return _agent(lambda name: app.TOOLS[name])(question)

    try:
        sweep(agent, "Charge order 42", tools_from=["shop_tools:TOOLS"]).assert_ok()
    finally:
        go.set()
        threads[0].join(30)
    assert app.RUNS == []


@pytest.mark.skipif(sys.version_info < (3, 12), reason="no sys.monitoring")
@pytest.mark.parametrize("free", [(), (3,), (3, 4)])
def test_the_sweep_takes_a_free_monitoring_id_and_gives_it_back(app: Any, free: Any) -> None:
    """With none free, the search for other references is all there is, as before 3.12."""
    monitoring: Any = sys.monitoring  # type: ignore[attr-defined]
    used = lambda: {i: monitoring.get_tool(i) for i in range(6)}  # noqa: E731
    before = used()
    seen: list[dict[int, str | None]] = []
    taken = [i for i in (3, 4) if i not in free and before[i] is None]
    for i in taken:
        monitoring.use_tool_id(i, "another tool")
    try:
        at_start = used()

        def call(**args: Any) -> None:
            seen.append(used())
            app.charge(**args)

        sweep(_by_name(call), "Charge order 42", tools_from=["shop_tools:TOOLS"])
        assert used() == at_start
        assert monitoring.get_local_events(5, app.charge.__code__) == 0
    finally:
        for i in taken:
            monitoring.free_tool_id(i)
    assert seen and all(
        {i for i in range(6) if now[i] != at_start[i]} == ({max(free)} if free else set())
        for now in seen
    )
    assert bool(app.RUNS) == (not free)


def test_a_single_function_is_found_where_another_module_imports_it(app: Any) -> None:
    del app.TOOLS
    spec = ["shop_tools:charge"]
    sweep(_agent(lambda name: app.charge), "Charge order 42", tools_from=spec).assert_ok()
    sys.modules["shop_agent"].charge = app.charge  # type: ignore[attr-defined]
    lookup = lambda name: sys.modules["shop_agent"].charge  # noqa: E731
    report = sweep(_agent(lookup), "Charge order 42", tools_from=spec)
    assert app.RUNS == []
    assert "shop_agent:charge" in next(r for r in report.results if r.tool == "charge").detail
