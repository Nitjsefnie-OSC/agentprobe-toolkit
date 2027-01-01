"""Where else an app holds a tool function that ``tools_from`` stubs.

The sweep replaces one module attribute. A copy of the registry, another module's import
of it or a closure still leads to the real function, so the sweep looks for those holders
before it scripts a call.
"""

from __future__ import annotations

import gc
import os
import sys
import types
import weakref
from collections.abc import Sequence
from typing import Any

#: A ``tools_from`` entry: its module, the attribute and the real object there.
Entry = tuple[types.ModuleType, str, Any]

#: A dict that has a tool's function beside its name or its schema, and the function's key.
Record = tuple[dict[Any, Any], Any, str]

#: Nothing is called through these: running code's local variables, and what AgentProbe or
#: a test runner keeps of the objects it patched or passed in.
_LOCALS = (types.FrameType, types.GeneratorType, types.CoroutineType, types.AsyncGeneratorType)
_BOOKKEEPING = {"agentprobe", "_pytest", "unittest"}
_HERE = os.path.dirname(os.path.abspath(__file__)) + os.sep


def other_references(
    entries: Sequence[Entry],
    functions: Sequence[tuple[str, Any]],
    stand_ins: Sequence[tuple[str, Any]] = (),
) -> tuple[dict[str, str], list[Record]]:
    """``{tool: place}`` for each of *functions*, given as (tool, function), that the app also
    holds outside *entries*, and the records that hold one: the sweep stubs the function in a
    record too, so a record doesn't count as a place. *stand_ins* are the stubs of a run that
    has ended: an app that copied its registry during that run holds these.

    A function that is only a global of a module or an attribute of a class isn't
    reported: it is one wherever it's defined or imported, called through it or not."""
    search = _Search(entries, functions, stand_ins)
    found = search.run()
    if found:
        del search  # it keeps what it saw alive
        gc.collect()  # a reference cycle an earlier run left behind isn't the app's
        search = _Search(entries, functions, stand_ins)
        found = search.run()
    return found, search.records


class _Search:
    def __init__(
        self,
        entries: Sequence[Entry],
        functions: Sequence[tuple[str, Any]],
        stand_ins: Sequence[tuple[str, Any]],
    ) -> None:
        # A LangChain tool is stubbed wherever it's held. A class is held by its instances and
        # methods, which says nothing about dispatch.
        self.functions = [
            (name, fn)
            for name, fn in (*functions, *stand_ins)
            if not (isinstance(fn, type) or _is_langchain_tool(fn))
        ]
        self.registries = {
            id(obj): obj
            for _, _, obj in entries
            if any(_holds(obj, fn) for _, fn in self.functions)
        }
        self.registered = {(id(vars(module)), attr) for module, attr, _ in entries}
        self.tools = {id(fn) for _, fn in functions}
        self.objects: dict[int, Any] = {}  # every object seen, kept alive so its id stays its own
        self.holders: dict[int, list[int]] = {}
        self.records: list[Record] = []

    def run(self) -> dict[str, str]:
        functions = [fn for _, fn in self.functions]
        self._walk([*self.registries.values(), *functions, *self._weakly_held(functions)])
        found = {}
        for name, fn in self.functions:
            place = self._place(id(fn), set())
            for key, registry in self.registries.items():
                if place is None and _holds(registry, fn):
                    place = self._place(key, set())
            if place is not None:
                found[name] = place
        return found

    def _weakly_held(self, functions: list[Any]) -> list[Any]:
        """The references through which each WeakValueDictionary holds one of *functions*.
        The garbage collector doesn't count them as holders."""
        refs = []
        for fn in functions:
            for ref in weakref.getweakrefs(fn):
                if isinstance(ref, weakref.KeyedRef):
                    self.holders.setdefault(id(fn), []).append(id(ref))
                    refs.append(ref)
        return refs

    def _walk(self, level: list[Any]) -> None:
        """Follow the holders up to a namespace, a function or an app's own object. One
        pass over the heap per level, whatever the number of tools."""
        mark = object()  # marks the argument tuple of the call, which holds its arguments too
        while level:
            self.objects.update((id(obj), obj) for obj in level)
            wanted = {id(obj) for obj in level}
            above: list[Any] = []
            seen = gc.get_referrers(*level, mark)
            ours = {id(x) for x in (level, above, seen)} | {id(x) for x in vars(self).values()}
            for holder in seen:
                if id(holder) in ours or isinstance(holder, _LOCALS) or _bookkeeping(holder):
                    continue
                held = {id(obj) for obj in gc.get_referents(holder)}
                if id(mark) in held:
                    continue
                for key in held & wanted:
                    self.holders.setdefault(key, []).append(id(holder))
                if id(holder) in self.objects:
                    continue
                self.objects[id(holder)] = holder
                if _passes_through(holder) and id(holder) not in self.registries:
                    above.append(holder)
            seen.clear()  # or the next pass finds this list
            level = above

    def _place(self, key: int, looked: set[int]) -> str | None:
        """Where the app holds the object *key*, or None if only its registry does, or if it's
        in *looked*, the objects this search has been through."""
        if key in looked:
            return None
        looked.add(key)
        for holder in self.holders.get(key, []):
            if holder in self.registries or holder in self.tools:
                continue
            place = self._described(self.objects[holder], key, looked)
            if place is not None:
                return place
        return None

    def _described(self, holder: Any, key: int, looked: set[int]) -> str | None:
        held = self.objects[key]
        if _is_namespace(holder):
            module = dict.get(holder, "__name__")
            for attr, value in dict.items(holder):
                if value is held and not self._expected(id(holder), module, attr, held):
                    return f"{module}:{attr}"
            return None
        if isinstance(holder, types.FunctionType):
            return f"the function {_name(holder)}"
        if isinstance(holder, type):
            return f"the class {_name(holder)}"
        if not _passes_through(holder):
            # A LangChain tool made from the function is stubbed itself.
            return None if _is_langchain_tool(holder) else f"an object of {_name(type(holder))}"
        owners = [self.objects[k] for k in self.holders.get(id(holder), [])]
        if any(isinstance(owner, type) for owner in owners) and self._is_tool(held):
            return None  # an attribute of a class, as a method is
        records = self._records(holder, held, owners)
        if records:
            self.records += records
            return None
        return self._place(id(holder), looked)

    def _records(self, holder: Any, held: Any, owners: list[Any]) -> list[Record]:
        """*holder* as a record of the tool *held*, once for each key it's under:
        ``{"name": "charge", "fn": charge}``, or with the tool's schema in place of its name.
        Not the attributes of an object, and not a dict that has the tool as a key too:
        a stub can't take that place."""
        if (
            type(holder) is not dict
            or any(getattr(owner, "__dict__", None) is holder for owner in owners)
            or any(key is held for key in holder)
        ):
            return []
        for name, fn in self.functions:
            if fn is held and _names(holder, name):
                return [(holder, key, name) for key, value in holder.items() if value is held]
        return []

    def _is_tool(self, held: Any) -> bool:
        if isinstance(held, (staticmethod, classmethod)):
            held = held.__func__
        return id(held) in self.tools

    def _expected(self, namespace: int, module: Any, attr: Any, held: Any) -> bool:
        if (namespace, attr) in self.registered:
            return True
        if id(held) not in self.registries:
            return self._is_tool(held)
        # A single function named with tools_from is also a global where it's defined.
        defined = (getattr(held, "__module__", None), getattr(held, "__name__", None))
        return defined == (module, attr)


def _holds(registry: Any, fn: Any) -> bool:
    if isinstance(registry, dict):
        return any(value is fn for value in registry.values())
    if isinstance(registry, (list, tuple)):
        return any(value is fn for value in registry)
    return registry is fn


def _names(record: dict[Any, Any], name: str) -> bool:
    """*record* has the tool's name as a value, or a schema with it."""
    for value in record.values():
        if type(value) is dict:
            function = value.get("function")
            if name in (value.get("name"), function.get("name") if type(function) is dict else ""):
                return True
        elif type(value) is str and value == name:
            return True
    return False


def _is_namespace(obj: Any) -> bool:
    """*obj* is the globals of a module or of code run with ``exec``."""
    if not isinstance(obj, dict):
        return False
    module = sys.modules.get(str(dict.get(obj, "__name__")))
    return dict.__contains__(obj, "__builtins__") or getattr(module, "__dict__", None) is obj


def _passes_through(obj: Any) -> bool:
    """*obj* is a plain container (a dict, a cell, a bound method) or a
    WeakValueDictionary or its entry: who holds it decides."""
    if _is_namespace(obj) or isinstance(obj, (types.FunctionType, type)):
        return False
    return type(obj).__module__ in ("builtins", "collections") or isinstance(
        obj, (dict, list, tuple, set, weakref.WeakValueDictionary, weakref.KeyedRef)
    )


def _bookkeeping(obj: Any) -> bool:
    if isinstance(obj, types.FunctionType):
        return obj.__code__.co_filename.startswith(_HERE)
    if _is_namespace(obj):
        owner = dict.get(obj, "__name__")
    else:
        owner = (obj if isinstance(obj, type) else type(obj)).__module__
    return str(owner).partition(".")[0] in _BOOKKEEPING


def _is_langchain_tool(obj: Any) -> bool:
    tools = sys.modules.get("langchain_core.tools")
    return isinstance(obj, getattr(tools, "BaseTool", ()))


def _name(obj: Any) -> str:
    return f"{obj.__module__}.{obj.__qualname__}"
