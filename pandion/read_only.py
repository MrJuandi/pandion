"""Lists and dicts that refuse writes, for data that several scenarios hold as one object.

They are ``list`` and ``dict`` to ``isinstance``, ``==``, JSON and numpy. ``deepcopy``, ``copy`` and pickle give plain
lists and dicts all the way down, so a copy is writable and a worker process receives ordinary data.
"""
from __future__ import annotations

from typing import Any


def _refuse(self, *args, **kwargs):
    raise TypeError("this part of a loaded scenario is shared and read only; change a deepcopy of the scenario")


def _plain(value: Any) -> Any:
    """A writable copy made of plain lists and dicts; numbers and strings are passed on."""
    if isinstance(value, _FlatList):
        return value[:]
    if isinstance(value, list):
        return [_plain(item) if isinstance(item, (list, dict)) else item for item in value]
    return {key: _plain(item) if isinstance(item, (list, dict)) else item for key, item in value.items()}


class ReadOnlyList(list):
    __slots__ = ()
    __setitem__ = __delitem__ = __iadd__ = __imul__ = _refuse
    append = extend = insert = pop = remove = sort = reverse = clear = _refuse

    def __copy__(self) -> list:
        return list(self)

    def __deepcopy__(self, memo) -> list:
        return _plain(self)

    def __reduce__(self):
        return list, (), None, iter(_plain(self))


class ReadOnlyDict(dict):
    __slots__ = ()
    __setitem__ = __delitem__ = __ior__ = _refuse
    clear = pop = popitem = setdefault = update = _refuse

    def __copy__(self) -> dict:
        return dict(self)

    def __deepcopy__(self, memo) -> dict:
        return _plain(self)

    def __reduce__(self):
        return dict, (), None, None, iter(_plain(self).items())


class _FlatList(ReadOnlyList):
    """One that holds no list or dict, so a slice copies it: most of a case is rows of a grid."""
    __slots__ = ()

    def __deepcopy__(self, memo) -> list:
        return self[:]

    def __reduce__(self):
        return list, (), None, iter(self[:])


def read_only(value: Any) -> Any:
    """``value`` with every list and dict in it replaced by one that refuses writes; numbers and strings stay."""
    if isinstance(value, (ReadOnlyList, ReadOnlyDict)):  # read only all the way down, and may be shared
        return value
    if isinstance(value, list):
        if any(isinstance(item, (list, dict)) for item in value):
            return ReadOnlyList([read_only(item) if isinstance(item, (list, dict)) else item for item in value])
        return _FlatList(value)
    if isinstance(value, dict):
        return ReadOnlyDict({key: read_only(item) if isinstance(item, (list, dict)) else item
                             for key, item in value.items()})
    return value
