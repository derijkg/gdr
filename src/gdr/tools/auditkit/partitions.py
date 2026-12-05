from __future__ import annotations
from collections import Counter
from typing import AbstractSet, Generic, TypeVar

T = TypeVar('T')


class MecePartition(Generic[T]):

    def __init__(self, buckets: dict[str, AbstractSet[T]]) -> None:
        self._lookup: dict[T, str] = {}
        for (bucket_name, members) in buckets.items():
            for item in members:
                if item in self._lookup:
                    raise ValueError(f'Non-MECE overlap: {item!r} in both {self._lookup[item]!r} and {bucket_name!r}')
                self._lookup[item] = bucket_name
        self.unaccounted: Counter[T] = Counter()

    def classify(self, item: T) -> str | None:
        bucket = self._lookup.get(item)
        if bucket is None:
            self.unaccounted[item] += 1
        return bucket

    def reset(self) -> None:
        self.unaccounted.clear()