"""Document-id sets.

Meilisearch stores every posting list, facet value and filter result as a
RoaringBitmap, so ``AND`` / ``OR`` / ``NOT`` are compressed, word-parallel set
operations.  RactoSearch does the same:

* ``"roaring"`` (default when installed) — ``pyroaring.BitMap``, a binding to
  CRoaring (C, SIMD).  Memory scales with the number of members, which matters
  for large vocabularies of rare words.  ``pip install ractogateway[search]``.
* ``"int"`` — :class:`IntDocSet`, a zero-dependency fallback that uses a
  CPython ``int`` as a dense bitset.  ``&``, ``|`` and ``bit_count()`` run as C
  loops, so it is fast, but every set costs ``max_doc_id / 8`` bytes; use it
  for indexes up to roughly 100k documents.

Both expose the same operator surface: ``| & - ^``, ``len``, ``in``, ``iter``
(ascending), ``bool``, ``update``, ``discard``, ``copy``.  Code that holds a set
owned by the index must never use in-place operators on it.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from functools import reduce
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

_REPR_ITEMS = 10

BitsetBackend = Literal["auto", "roaring", "int"]

_BYTE_BITS: tuple[tuple[int, ...], ...] = tuple(
    tuple(i for i in range(8) if (b >> i) & 1) for b in range(256)
)


class DocSet(Protocol):
    """Structural type shared by ``pyroaring.BitMap`` and :class:`IntDocSet`."""

    def __or__(self, other: Any) -> Any: ...
    def __and__(self, other: Any) -> Any: ...
    def __sub__(self, other: Any) -> Any: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[int]: ...
    def __contains__(self, item: object) -> bool: ...
    def update(self, *iterables: Iterable[int]) -> None: ...
    def discard(self, value: int) -> None: ...
    def copy(self) -> Any: ...


def _iter_bits(bits: int) -> Iterator[int]:
    if bits <= 0:
        return
    data = bits.to_bytes((bits.bit_length() + 7) // 8, "little")
    for byte_index, byte in enumerate(data):
        if byte:
            base = byte_index << 3
            for offset in _BYTE_BITS[byte]:
                yield base + offset


def _bits_from_ids(ids: Iterable[int]) -> int:
    id_list = ids if isinstance(ids, list) else list(ids)
    if not id_list:
        return 0
    buf = bytearray((max(id_list) >> 3) + 1)
    for i in id_list:
        buf[i >> 3] |= 1 << (i & 7)
    return int.from_bytes(buf, "little")


class IntDocSet:
    """Dense bitset over a Python ``int`` (pure-Python fallback backend)."""

    __slots__ = ("_bits",)

    def __init__(self, ids: Iterable[int] = ()) -> None:
        self._bits = _bits_from_ids(ids)

    @classmethod
    def _wrap(cls, bits: int) -> IntDocSet:
        out = cls.__new__(cls)
        out._bits = bits
        return out

    def __or__(self, other: IntDocSet) -> IntDocSet:
        return IntDocSet._wrap(self._bits | other._bits)

    def __and__(self, other: IntDocSet) -> IntDocSet:
        return IntDocSet._wrap(self._bits & other._bits)

    def __sub__(self, other: IntDocSet) -> IntDocSet:
        return IntDocSet._wrap(self._bits & ~other._bits)

    def __xor__(self, other: IntDocSet) -> IntDocSet:
        return IntDocSet._wrap(self._bits ^ other._bits)

    def __len__(self) -> int:
        return self._bits.bit_count()

    def __bool__(self) -> bool:
        return self._bits != 0

    def __iter__(self) -> Iterator[int]:
        return _iter_bits(self._bits)

    def __contains__(self, item: object) -> bool:
        return isinstance(item, int) and item >= 0 and bool((self._bits >> item) & 1)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, IntDocSet) and other._bits == self._bits

    def __hash__(self) -> int:
        return hash(self._bits)

    def __repr__(self) -> str:
        preview = list(self)[:_REPR_ITEMS]
        return f"IntDocSet({preview}{'...' if len(self) > _REPR_ITEMS else ''})"

    def update(self, *iterables: Iterable[int]) -> None:
        for it in iterables:
            self._bits |= _bits_from_ids(it)

    def add(self, value: int) -> None:
        self._bits |= 1 << value

    def discard(self, value: int) -> None:
        self._bits &= ~(1 << value)

    def copy(self) -> IntDocSet:
        return IntDocSet._wrap(self._bits)

    def to_bytes(self) -> bytes:
        return self._bits.to_bytes((self._bits.bit_length() + 7) // 8, "little")


def roaring_available() -> bool:
    try:
        import pyroaring  # noqa: F401
    except ImportError:
        return False
    return True


def resolve_backend(backend: BitsetBackend) -> type[Any]:
    """Return the set class for *backend* (``"auto"`` prefers Roaring)."""
    if backend == "int":
        return IntDocSet
    if backend == "roaring" or (backend == "auto" and roaring_available()):
        try:
            from pyroaring import BitMap
        except ImportError as exc:
            raise ImportError(
                "The 'roaring' bitset backend requires pyroaring. "
                "Install it with:  pip install ractogateway[search]"
            ) from exc
        roaring_cls: type[Any] = BitMap
        return roaring_cls
    return IntDocSet


def union_all(cls: type[Any], sets: Iterable[Any]) -> Any:
    """Union of many sets, using CRoaring's multi-way union when available."""
    items = list(sets)
    if not items:
        return cls()
    if len(items) == 1:
        return items[0]
    if hasattr(cls, "union") and cls is not IntDocSet:
        return cls.union(*items)
    return reduce(lambda a, b: a | b, items)


def intersect_all(cls: type[Any], sets: Iterable[Any]) -> Any:
    items = sorted(sets, key=len)
    if not items:
        return cls()
    out = items[0]
    for s in items[1:]:
        if not out:
            break
        out = out & s
    return out


def to_numpy(docset: Any, np_module: Any) -> NDArray[np.intp]:
    """Vectorised conversion of a doc set to a sorted numpy index array."""
    if isinstance(docset, IntDocSet):
        data = docset.to_bytes()
        if not data:
            return np_module.empty(0, dtype=np_module.intp)  # type: ignore[no-any-return,unused-ignore]
        unpacked = np_module.unpackbits(
            np_module.frombuffer(data, dtype=np_module.uint8), bitorder="little"
        )
        return np_module.flatnonzero(unpacked)  # type: ignore[no-any-return,unused-ignore]
    if hasattr(docset, "to_array"):
        arr = np_module.frombuffer(docset.to_array(), dtype=np_module.uint32)
        return arr.astype(np_module.intp)  # type: ignore[no-any-return,unused-ignore]
    return np_module.fromiter(iter(docset), dtype=np_module.intp, count=len(docset))  # type: ignore[no-any-return,unused-ignore]
