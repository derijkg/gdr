from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Generic, Protocol, Sequence, TypeVar

RawT = TypeVar('RawT')
PrepT = TypeVar('PrepT')
ParsedT = TypeVar('ParsedT')


class _NoMatchType:
    __slots__ = ()

    def __repr__(self) -> str:
        return 'NO_MATCH'


NO_MATCH = _NoMatchType()


@dataclass(frozen=True)
class NamedInvariant(Generic[PrepT, ParsedT]):
    name: str
    check: Callable[[PrepT, ParsedT], bool]


@dataclass(frozen=True)
class SkipRule(Generic[PrepT]):
    name: str
    matches: Callable[[PrepT], bool]


@dataclass(frozen=True)
class CaseRule(Generic[PrepT, ParsedT]):
    name: str
    try_parse: Callable[[PrepT], ParsedT | _NoMatchType]
    exclude_if: Callable[[PrepT], bool] | None = None
    invariants: Sequence[NamedInvariant[PrepT, ParsedT]] = ()


class StructureAdapter(Protocol[RawT]):

    def fingerprint_coarse(self, raw: RawT) -> str:
        ...

    def fingerprint_detail(self, raw: RawT) -> str:
        ...

    def extract_metrics(self, raw: RawT, parsed: Any | None) -> dict[str, float | int]:
        ...

    def serialize(self, raw: RawT) -> Any:
        ...


@dataclass(frozen=True)
class DomainSpec(Generic[RawT, PrepT]):
    name: str
    version: str
    adapter: StructureAdapter[RawT]
    case_rules: Sequence[CaseRule[PrepT, Any]]
    prepare: Callable[[RawT], PrepT] = lambda x: x
    skip_rules: Sequence[SkipRule[PrepT]] = ()
    exception_reasons: dict[type[Exception], str] = field(default_factory=dict)
    partitions: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QuarantineEnvelope:
    record_id: str | int | None
    reason: str
    shape_coarse: str
    shape_detail: str | None
    matched_rules: tuple[str, ...]
    failed_invariant: str | None
    detail: str
    raw_snapshot: Any
    rule_version: str
    metrics: dict[str, float | int] = field(default_factory=dict)
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass(frozen=True)
class GatePolicy:
    max_quarantine_rate: float = 0.05
    max_ambiguous_rate: float = 0.01
    max_suppressed_error_rate: float = 0.0
    max_unaccounted_partition_count: int | None = 0
    max_bucket_entropy_bits: float = 1.0
    max_minority_mass: float = 0.15
    max_profile_jsd: float = 0.15
    max_bucket_share_jsd: float = 0.15
    max_metric_cohens_d: float | None = None
    min_bucket_count: int = 20