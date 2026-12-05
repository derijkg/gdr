from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Generic, Mapping, TypeVar

T = TypeVar('T')


@dataclass
class OnlineStats:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    min_val: float = math.inf
    max_val: float = -math.inf

    def update(self, value: float | int) -> None:
        if isinstance(value, bool):
            return
        x = float(value)
        if not math.isfinite(x):
            return
        self.count += 1
        if x < self.min_val:
            self.min_val = x
        if x > self.max_val:
            self.max_val = x
        delta = x - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (x - self.mean)

    @property
    def stdev(self) -> float:
        return math.sqrt(self.m2 / (self.count - 1)) if self.count >= 2 else 0.0

    def to_dict(self, *, round_digits: int | None = 4) -> dict[str, float | int]:
        if self.count == 0:
            return {'count': 0, 'mean': 0.0, 'stdev': 0.0, 'min': 0.0, 'max': 0.0}
        if round_digits is None:
            return {
                'count': self.count,
                'mean': self.mean,
                'stdev': self.stdev,
                'min': self.min_val,
                'max': self.max_val,
            }
        return {
            'count': self.count,
            'mean': round(self.mean, round_digits),
            'stdev': round(self.stdev, round_digits),
            'min': round(self.min_val, round_digits),
            'max': round(self.max_val, round_digits),
        }


class ReservoirSampler(Generic[T]):
    def __init__(self, k: int = 3, *, seed: int = 42) -> None:
        self.k = k
        self.seen = 0
        self.samples: list[T] = []
        self._rng = random.Random(seed)

    def add(self, item: T) -> None:
        self.seen += 1
        if len(self.samples) < self.k:
            self.samples.append(item)
        else:
            idx = self._rng.randint(0, self.seen - 1)
            if idx < self.k:
                self.samples[idx] = item

    def add_lazy(self, factory: Callable[[], T]) -> None:
        self.seen += 1
        if len(self.samples) < self.k:
            self.samples.append(factory())
        else:
            idx = self._rng.randint(0, self.seen - 1)
            if idx < self.k:
                self.samples[idx] = factory()


def shannon_entropy_bits(counts: Mapping[str, int]) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    ent = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            ent -= p * math.log2(p)
    return round(ent, 4)


def minority_mass(counts: Mapping[str, int], *, exclude_majority_keys: tuple[str, ...] = ('__OTHER__',)) -> float:
    total = sum(counts.values())
    if total == 0:
        return 0.0
    eligible = [c for k, c in counts.items() if k not in exclude_majority_keys]
    top = max(eligible) if eligible else 0
    return round(1.0 - top / total, 4)


def jensen_shannon_divergence(p_counts: Mapping[str, int], q_counts: Mapping[str, int]) -> float:
    total_p = sum(p_counts.values())
    total_q = sum(q_counts.values())
    if total_p == 0 and total_q == 0:
        return 0.0
    if total_p == 0 or total_q == 0:
        return 1.0
    jsd = 0.0
    for key in set(p_counts) | set(q_counts):
        p = p_counts.get(key, 0) / total_p
        q = q_counts.get(key, 0) / total_q
        m = 0.5 * (p + q)
        if p > 0:
            jsd += 0.5 * p * math.log2(p / m)
        if q > 0:
            jsd += 0.5 * q * math.log2(q / m)
    return round(max(0.0, min(1.0, jsd)), 4)