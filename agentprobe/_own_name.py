"""Refuses a call to a tool's real function, whatever name the app calls it by (Python 3.12+).

The sweep stubs a tool in the registry ``tools_from`` names. A call to the function itself
goes past that stub. ``sys.monitoring`` sees the function start and can raise before its
first line runs.
"""

from __future__ import annotations

import inspect
import sys
import types
from collections.abc import Iterable
from typing import Any

from agentprobe._intercept import (
    _LOCK,
    OWN_NAME,
    RealToolError,
    _closed,
    after_work_ends,
    current_scope,
)

#: Python names the other IDs: debuggers, coverage tools, profilers and optimizers.
_IDS = (4, 3)

_EMPTY = object()

#: A tool's name, a function that its call runs, the object it's a method of, and whether that
#: object comes from a decorator's function around it.
_Tool = tuple[str, types.FunctionType, Any, bool]


class _Watch:
    """What is watched until work from every sweep block has ended."""

    tool_id: int | None = None
    #: id(code) -> the code, which two functions can share, and the tools that run it.
    tools: dict[int, tuple[types.CodeType, list[_Tool]]] = {}


def refuse_real_calls(tools: Iterable[tuple[str, Any]]) -> None:
    """Refuse calls to *tools*, given as (name, function), from sweep blocks and the work they
    started. Does nothing before Python 3.12, or if no monitoring ID is free."""
    monitoring = getattr(sys, "monitoring", None)
    if monitoring is None:
        return
    with _LOCK:
        if _Watch.tool_id is None:
            _Watch.tool_id = _take_id(monitoring)
        if _Watch.tool_id is None:
            return
        for name, tool in tools:
            for function, bound, inner in _functions(tool):
                code = function.__code__
                watched = _Watch.tools.setdefault(id(code), (code, []))[1]
                watched.append((name, function, bound, inner))
                monitoring.set_local_events(_Watch.tool_id, code, monitoring.events.PY_START)
    after_work_ends(_release)


def _take_id(monitoring: Any) -> int | None:
    for tool_id in _IDS:
        try:
            monitoring.use_tool_id(tool_id, "agentprobe")
        except ValueError:
            continue
        monitoring.register_callback(tool_id, monitoring.events.PY_START, _started)
        return tool_id
    return None


def _release() -> None:
    with _LOCK:
        if _Watch.tool_id is None:
            return  # released already, by another run's cleanup
        monitoring: Any = sys.monitoring  # type: ignore[attr-defined]
        for code, _ in _Watch.tools.values():
            monitoring.set_local_events(_Watch.tool_id, code, 0)
        monitoring.register_callback(_Watch.tool_id, monitoring.events.PY_START, None)
        monitoring.free_tool_id(_Watch.tool_id)
        _Watch.tools.clear()
        _Watch.tool_id = None


def _functions(tool: Any) -> list[tuple[types.FunctionType, Any, bool]]:
    """The Python functions behind *tool*: its own, and the ones a decorator put in
    ``__wrapped__``. Each has the object it's a method of or ``_EMPTY``, and True if that
    object is the one a decorated method is bound to. None for a class or for a callable
    written in C that wraps nothing."""
    found = []
    method_of: Any = _EMPTY
    for _ in range(20):
        if isinstance(tool, type):
            break
        target: Any = tool
        bound: Any = _EMPTY
        if not isinstance(tool, (types.FunctionType, types.MethodType)):
            target = getattr(type(tool), "__call__", None)  # noqa: B004
            if not isinstance(inspect.getattr_static(type(tool), "__call__", None), staticmethod):
                bound = tool
        if isinstance(target, types.MethodType):
            target, bound = target.__func__, target.__self__
        if isinstance(target, types.FunctionType):
            own = bound is not _EMPTY
            found.append((target, bound if own else method_of, not own))
        if isinstance(tool, types.MethodType):
            method_of = bound
        tool = getattr(tool, "__wrapped__", None)
    return found


def _started(code: types.CodeType, _offset: int) -> None:
    scope = current_scope()
    watched = _Watch.tools.get(id(code))
    if scope is None or watched is None:
        return
    name = _called(watched[1], sys._getframe(1))
    if name is None:
        return
    if not scope.active:
        raise _closed(f"a call to tool {name!r}")
    if scope.tools == "stub":
        scope.kept[name] = OWN_NAME
        raise RealToolError(
            f"refused a call to tool {name!r}: the app called its real function, which isn't "
            "the one tools_from names. The function didn't run."
        )


def _called(tools: list[_Tool], frame: types.FrameType) -> str | None:
    """Which of *tools* the call that starts *frame* runs, or None if it's another function
    with the same code: a decorator's wrapper, or a method of another object.

    shortcut: functions of one factory that differ only in a default value count as one,
    until an event names the function it's for."""
    values = frame.f_locals
    for name, function, bound, inner in tools:
        if (
            function.__globals__ is frame.f_globals
            and _closes_over(function, values)
            and (bound is _EMPTY or _is_for(bound, _first_argument(frame.f_code, values), inner))
        ):
            return name
    return None


def _first_argument(code: types.CodeType, values: Any) -> Any:
    if code.co_argcount:
        return values.get(code.co_varnames[0])
    if code.co_flags & inspect.CO_VARARGS:
        return next(iter(values.get(code.co_varnames[code.co_kwonlyargcount], ())), None)
    return None


def _is_for(bound: Any, first: Any, inner: bool) -> bool:
    """Whether a call with *first* as its first argument is one of the tool bound to *bound*.
    The function inside a method's decorator may take no ``self``, so there only another object
    of the same class says it isn't."""
    return first is bound or (inner and type(bound) not in type(first).__mro__)


def _closes_over(function: types.FunctionType, values: Any) -> bool:
    """The variables *function* takes from around it are the ones in *values*."""
    for name, cell in zip(function.__code__.co_freevars, function.__closure__ or (), strict=True):
        try:
            held = cell.cell_contents
        except ValueError:  # not assigned yet
            held = _EMPTY
        if values.get(name, _EMPTY) is not held:
            return False
    return True
