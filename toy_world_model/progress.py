from __future__ import annotations

from typing import Any, Generic, Iterable, Iterator, TypeVar

T = TypeVar("T")


class _NullProgress(Generic[T]):
    def __init__(self, iterable: Iterable[T] | None = None, **_: Any) -> None:
        self.iterable = iterable

    def __iter__(self) -> Iterator[T]:
        if self.iterable is None:
            return iter(())
        return iter(self.iterable)

    def update(self, _: int = 1) -> None:
        return None

    def set_description(self, *_: Any, **__: Any) -> None:
        return None

    def set_postfix(self, *_: Any, **__: Any) -> None:
        return None

    def close(self) -> None:
        return None


try:
    from tqdm.auto import tqdm as _tqdm
except ImportError:

    def tqdm(iterable: Iterable[T] | None = None, **kwargs: Any) -> _NullProgress[T]:
        return _NullProgress(iterable=iterable, **kwargs)

else:

    def tqdm(iterable: Iterable[T] | None = None, **kwargs: Any) -> Any:
        return _tqdm(iterable=iterable, **kwargs)
