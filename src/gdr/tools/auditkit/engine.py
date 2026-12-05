from __future__ import annotations

import copy
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Generic, Iterable, Literal, Sequence

from .contracts import (
    NO_MATCH,
    CaseRule,
    DomainSpec,
    GatePolicy,
    NamedInvariant,
    PrepT,
    QuarantineEnvelope,
    RawT,
    SkipRule,
    StructureAdapter,
)
from .stats import OnlineStats, ReservoirSampler, jensen_shannon_divergence, minority_mass, shannon_entropy_bits


@dataclass(frozen=True)
class GateDecision:
    passed: bool
    violations: list[str]


@dataclass(frozen=True)
class RunProfile:
    spec_name: str
    rule_version: str
    total_count: int
    excluded_count: int
    quarantine_count: int
    reason_counts: dict[str, int]
    bucket_profiles: dict[str, dict[str, Any]]

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2)

    @classmethod
    def from_json(cls, payload: str) -> RunProfile:
        data = json.loads(payload)
        allowed = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in allowed})


@dataclass
class _BucketAccumulator:
    count: int = 0
    coarse_shapes: Counter[str] = field(default_factory=Counter)
    detail_shapes: Counter[str] = field(default_factory=Counter)
    samples_by_shape: dict[str, ReservoirSampler[Any]] = field(default_factory=dict)
    metrics: dict[str, OnlineStats] = field(default_factory=lambda: defaultdict(OnlineStats))
    max_tracked_shapes: int = 200
    seed: int = 42

    def record(self, shape_coarse: str, shape_detail: str | None, sample: Any, metrics: dict[str, float | int]) -> None:
        self.record_lazy(shape_coarse, shape_detail, lambda: sample, metrics)

    def record_lazy(
        self,
        shape_coarse: str,
        shape_detail: str | None,
        sample_fn: Callable[[], Any],
        metrics: dict[str, float | int],
    ) -> None:
        self.count += 1
        key = shape_coarse if len(self.coarse_shapes) < self.max_tracked_shapes or shape_coarse in self.coarse_shapes else '__OTHER__'
        self.coarse_shapes[key] += 1
        if shape_detail is not None:
            d_key = shape_detail if len(self.detail_shapes) < self.max_tracked_shapes or shape_detail in self.detail_shapes else '__OTHER__'
            self.detail_shapes[d_key] += 1
        if key not in self.samples_by_shape:
            self.samples_by_shape[key] = ReservoirSampler(k=3, seed=self.seed)
        self.samples_by_shape[key].add_lazy(sample_fn)
        for mk, mv in metrics.items():
            self.metrics[mk].update(mv)


@dataclass(frozen=True)
class _EvalOutcome:
    state: str
    case_name: str | None
    skip_name: str | None
    parsed: Any | None
    shape_coarse: str
    shape_detail: str | None
    metrics: dict[str, float | int]
    envelope: QuarantineEnvelope | None
    suppressed_rule_errors: tuple[str, ...] = ()


@dataclass
class AuditReport(Generic[RawT]):
    spec_name: str
    rule_version: str
    total_count: int = 0
    excluded_count: int = 0
    quarantine_count: int = 0
    excluded_counts: Counter[str] = field(default_factory=Counter)
    reason_counts: Counter[str] = field(default_factory=Counter)
    suppressed_rule_errors: Counter[str] = field(default_factory=Counter)
    partition_unaccounted: dict[str, dict[Any, int]] = field(default_factory=dict)
    valid: dict[str, list[tuple[RawT, Any]]] = field(default_factory=lambda: defaultdict(list))
    quarantine: list[QuarantineEnvelope] = field(default_factory=list)
    _buckets: dict[str, _BucketAccumulator] = field(default_factory=lambda: defaultdict(_BucketAccumulator))
    _q_summary_counts: Counter[tuple[str, tuple[str, ...], str | None, str]] = field(default_factory=Counter)
    _q_summary_samples: dict[tuple[str, tuple[str, ...], str | None, str], ReservoirSampler[Any]] = field(default_factory=dict)

    @property
    def evaluated_count(self) -> int:
        return self.total_count - self.excluded_count

    @property
    def valid_count(self) -> int:
        return sum(acc.count for acc in self._buckets.values())

    def quarantine_summary(self) -> list[dict[str, Any]]:
        return [
            {
                'reason': reason,
                'matched_rules': rules,
                'failed_invariant': inv,
                'shape': shape,
                'count': cnt,
                'samples': self._q_summary_samples[reason, rules, inv, shape].samples,
            }
            for (reason, rules, inv, shape), cnt in self._q_summary_counts.most_common()
        ]

    def quarantine_to_table(self):
        try:
            import pyarrow as pa
        except ImportError as exc:
            raise ImportError("quarantine_to_table requires PyArrow. Install with: pip install 'gdr[tabular]'") from exc
        rows = []
        for env in self.quarantine:
            d = asdict(env)
            d['matched_rules'] = list(env.matched_rules)
            d['raw_snapshot'] = json.dumps(env.raw_snapshot, ensure_ascii=False, default=str)
            d['metrics'] = json.dumps(env.metrics, ensure_ascii=False, default=str)
            rows.append(d)
        return pa.Table.from_pylist(rows)

    def bucket_profiles(
        self,
        *,
        entropy_warn_bits: float = 0.5,
        minority_warn: float = 0.05,
        min_count_for_warning: int = 20,
    ) -> dict[str, dict[str, Any]]:
        profiles: dict[str, dict[str, Any]] = {}
        for case_name, acc in self._buckets.items():
            ent = shannon_entropy_bits(acc.coarse_shapes)
            min_mass = minority_mass(acc.coarse_shapes)
            profiles[case_name] = {
                'count': acc.count,
                'entropy_bits': ent,
                'minority_mass': min_mass,
                'heterogeneous_warning': acc.count >= min_count_for_warning and (ent > entropy_warn_bits or min_mass > minority_warn),
                'coarse_shapes': [
                    {
                        'shape': s,
                        'count': c,
                        'pct': round(100.0 * c / acc.count, 2),
                        'samples': acc.samples_by_shape[s].samples,
                    }
                    for s, c in acc.coarse_shapes.most_common()
                ],
                'detail_shapes_sampled': dict(acc.detail_shapes.most_common(10)),
                'metric_stats': {k: v.to_dict(round_digits=4) for k, v in acc.metrics.items()},
            }
        return profiles

    def to_run_profile(self) -> RunProfile:
        return RunProfile(
            spec_name=self.spec_name,
            rule_version=self.rule_version,
            total_count=self.total_count,
            excluded_count=self.excluded_count,
            quarantine_count=self.quarantine_count,
            reason_counts=dict(self.reason_counts),
            bucket_profiles={
                name: {
                    'count': acc.count,
                    'coarse_shape_counts': dict(acc.coarse_shapes),
                    'entropy_bits': shannon_entropy_bits(acc.coarse_shapes),
                    'minority_mass': minority_mass(acc.coarse_shapes),
                    'metric_stats': {k: v.to_dict(round_digits=None) for k, v in acc.metrics.items()},
                }
                for name, acc in self._buckets.items()
            },
        )

    def evaluate_gate(self, policy: GatePolicy, *, baseline: RunProfile | None = None) -> GateDecision:
        if self.evaluated_count == 0:
            return GateDecision(False, ['No non-excluded records evaluated'])
        violations: list[str] = []
        q_rate = self.quarantine_count / self.evaluated_count
        amb_rate = self.reason_counts.get('AMBIGUOUS', 0) / self.evaluated_count
        supp_rate = sum(self.suppressed_rule_errors.values()) / self.evaluated_count
        if q_rate > policy.max_quarantine_rate:
            violations.append(f'Quarantine rate {q_rate:.2%} > {policy.max_quarantine_rate:.2%}')
        if amb_rate > policy.max_ambiguous_rate:
            violations.append(f'Ambiguous rate {amb_rate:.2%} > {policy.max_ambiguous_rate:.2%}')
        if supp_rate > policy.max_suppressed_error_rate:
            violations.append(f'Suppressed rule error rate {supp_rate:.2%} > {policy.max_suppressed_error_rate:.2%}')
        if policy.max_unaccounted_partition_count is not None:
            for p_name, counts in self.partition_unaccounted.items():
                total_unacc = sum(counts.values())
                if total_unacc > policy.max_unaccounted_partition_count:
                    violations.append(
                        f'Partition {p_name!r} unaccounted count {total_unacc} > {policy.max_unaccounted_partition_count}'
                    )
        for case_name, acc in self._buckets.items():
            if acc.count < policy.min_bucket_count:
                continue
            ent = shannon_entropy_bits(acc.coarse_shapes)
            min_mass = minority_mass(acc.coarse_shapes)
            if ent > policy.max_bucket_entropy_bits:
                violations.append(f'Bucket {case_name!r} entropy {ent}b > {policy.max_bucket_entropy_bits}b')
            if min_mass > policy.max_minority_mass:
                violations.append(f'Bucket {case_name!r} minority_mass {min_mass:.2%} > {policy.max_minority_mass:.2%}')
        if baseline is not None:
            drift = compare_profiles(baseline, self.to_run_profile(), min_bucket_count=policy.min_bucket_count)
            if drift['quarantine_reason_jsd'] > policy.max_profile_jsd:
                violations.append(
                    f"Quarantine reason drift JSD={drift['quarantine_reason_jsd']} > {policy.max_profile_jsd}"
                )
            if drift['bucket_share_jsd'] > policy.max_bucket_share_jsd:
                violations.append(
                    f"Bucket share drift JSD={drift['bucket_share_jsd']} > {policy.max_bucket_share_jsd}"
                )
            for case_name, b_drift in drift['buckets'].items():
                if not b_drift['comparable']:
                    continue
                if b_drift['shape_jsd'] > policy.max_profile_jsd:
                    violations.append(
                        f"Bucket {case_name!r} shape drift JSD={b_drift['shape_jsd']} > {policy.max_profile_jsd}"
                    )
                if policy.max_metric_cohens_d is not None:
                    for m_name, m_shift in b_drift.get('metric_shifts', {}).items():
                        d_val = m_shift.get('cohens_d')
                        if d_val is not None and d_val > policy.max_metric_cohens_d:
                            violations.append(
                                f"Bucket {case_name!r} metric {m_name!r} Cohen's d={d_val} > {policy.max_metric_cohens_d}"
                            )
        return GateDecision(passed=len(violations) == 0, violations=violations)


class AuditEngine(Generic[RawT, PrepT]):
    def __init__(
        self,
        spec: DomainSpec[RawT, PrepT],
        *,
        detail_sample_rate: float = 0.05,
        tier2_trigger: Callable[[RawT, Any, dict[str, float | int]], bool] | None = None,
        seed: int = 42,
        id_error_policy: Literal['quarantine', 'raise'] = 'quarantine',
    ) -> None:
        names = [r.name for r in spec.case_rules]
        if len(names) != len(set(names)):
            raise ValueError('CaseRule names must be unique.')
        if id_error_policy not in ('quarantine', 'raise'):
            raise ValueError(f"Unsupported id_error_policy {id_error_policy!r}; expected 'quarantine' or 'raise'.")
        self.spec = spec
        self.detail_sample_rate = detail_sample_rate
        self.tier2_trigger = tier2_trigger
        self.seed = seed
        self.id_error_policy = id_error_policy

    def _map_exception(self, exc: Exception, default: str) -> str:
        for exc_cls, label in self.spec.exception_reasons.items():
            if isinstance(exc, exc_cls):
                return label
        return default

    def _evaluate_one(
        self,
        raw: RawT,
        *,
        record_id: str | int | None = None,
        rng: random.Random | None = None,
        id_error: Exception | None = None,
    ) -> _EvalOutcome:
        adapter = self.spec.adapter
        shape_coarse_cache: str | None = None
        local_rng = rng or random.Random(self.seed)

        def get_shape_coarse() -> str:
            nonlocal shape_coarse_cache
            if shape_coarse_cache is None:
                shape_coarse_cache = adapter.fingerprint_coarse(raw)
            return shape_coarse_cache

        def make_quarantine(
            reason: str,
            rules_tuple: tuple[str, ...],
            inv: str | None,
            detail: str,
            parsed_obj: Any = None,
        ) -> _EvalOutcome:
            sc = get_shape_coarse()
            metrics = adapter.extract_metrics(raw, parsed_obj)
            shape_detail = adapter.fingerprint_detail(raw)
            full_detail = (
                f'{detail} | id_fn_error={type(id_error).__name__}: {id_error}'
                if id_error is not None
                else detail
            )
            env = QuarantineEnvelope(
                record_id=record_id,
                reason=reason,
                shape_coarse=sc,
                shape_detail=shape_detail,
                matched_rules=rules_tuple,
                failed_invariant=inv,
                detail=full_detail,
                raw_snapshot=adapter.serialize(raw),
                rule_version=self.spec.version,
                metrics=metrics,
            )
            return _EvalOutcome(f'QUARANTINE:{reason}', None, None, None, sc, shape_detail, metrics, env)

        try:
            prep = self.spec.prepare(raw)
        except Exception as exc:
            return make_quarantine(self._map_exception(exc, 'PREPARE_ERROR'), (), None, f'{type(exc).__name__}: {exc}')

        for skip in self.spec.skip_rules:
            try:
                if skip.matches(prep):
                    return _EvalOutcome(f'EXCLUDED:{skip.name}', None, skip.name, None, '', None, {}, None)
            except Exception as exc:
                return make_quarantine(
                    self._map_exception(exc, 'SKIP_ERROR'),
                    (skip.name,),
                    None,
                    f'{type(exc).__name__}: {exc}',
                )

        if id_error is not None:
            if self.id_error_policy == 'raise':
                raise id_error
            return make_quarantine(
                self._map_exception(id_error, 'ID_EXTRACTION_ERROR'),
                (),
                None,
                f'{type(id_error).__name__}: {id_error}',
            )

        sc = get_shape_coarse()
        matched: list[tuple[CaseRule[PrepT, Any], Any]] = []
        parse_errors: list[tuple[str, str, str]] = []
        for rule in self.spec.case_rules:
            try:
                if rule.exclude_if is not None and rule.exclude_if(prep):
                    continue
                res = rule.try_parse(prep)
            except Exception as exc:
                parse_errors.append((rule.name, self._map_exception(exc, 'PARSE_ERROR'), f'{type(exc).__name__}: {exc}'))
                continue
            if res is not NO_MATCH:
                matched.append((rule, res))

        if len(matched) == 0 and parse_errors:
            primary_reason = parse_errors[0][1]
            failed_rules = tuple(r_name for r_name, _, _ in parse_errors)
            combined_detail = ' | '.join(f'{r}: {msg}' for r, _, msg in parse_errors[:5])
            return make_quarantine(primary_reason, failed_rules, None, combined_detail)
        if len(matched) == 0:
            return make_quarantine('UNMATCHED', (), None, 'No CaseRule matched')
        if len(matched) > 1:
            return make_quarantine('AMBIGUOUS', tuple(r.name for r, _ in matched), None, 'Matched multiple CaseRules')

        rule, parsed = matched[0]
        metrics = adapter.extract_metrics(raw, parsed)
        for inv in rule.invariants:
            try:
                ok = inv.check(prep, parsed)
            except Exception as exc:
                return make_quarantine(
                    self._map_exception(exc, 'INVARIANT_FAILED'),
                    (rule.name,),
                    inv.name,
                    f'{type(exc).__name__}: {exc}',
                    parsed,
                )
            if not ok:
                return make_quarantine(
                    'INVARIANT_FAILED',
                    (rule.name,),
                    inv.name,
                    f'Invariant {inv.name!r} returned False',
                    parsed,
                )

        run_detail = local_rng.random() < self.detail_sample_rate or (
            self.tier2_trigger is not None and self.tier2_trigger(raw, parsed, metrics)
        )
        shape_detail = adapter.fingerprint_detail(raw) if run_detail else None
        suppressed = tuple(f'{r}:{reason}' for r, reason, _ in parse_errors)
        return _EvalOutcome(
            f'VALID:{rule.name}',
            rule.name,
            None,
            parsed,
            sc,
            shape_detail,
            metrics,
            None,
            suppressed_rule_errors=suppressed,
        )

    def run_stream(
        self,
        records: Iterable[RawT],
        *,
        valid_sink: Callable[[str, RawT, Any], None] | None = None,
        valid_record_sink: Callable[[str, str | int, RawT, Any], None] | None = None,
        quarantine_sink: Callable[[QuarantineEnvelope], None] | None = None,
        collect_valid: bool = False,
        collect_quarantine: bool = True,
        id_fn: Callable[[RawT], str | int] | None = None,
    ) -> AuditReport[RawT]:
        for part in self.spec.partitions.values():
            if hasattr(part, 'reset'):
                part.reset()
        local_rng = random.Random(self.seed)
        report: AuditReport[RawT] = AuditReport(spec_name=self.spec.name, rule_version=self.spec.version)
        for idx, raw in enumerate(records):
            id_exc: Exception | None = None
            if id_fn is not None:
                try:
                    rec_id: str | int | None = id_fn(raw)
                except Exception as exc:
                    rec_id = f'__row_{idx}__'
                    id_exc = exc
            else:
                rec_id = idx
            report.total_count += 1
            out = self._evaluate_one(raw, record_id=rec_id, rng=local_rng, id_error=id_exc)
            if out.suppressed_rule_errors:
                for key in out.suppressed_rule_errors:
                    report.suppressed_rule_errors[key] += 1
            if out.skip_name is not None:
                report.excluded_count += 1
                report.excluded_counts[out.skip_name] += 1
            elif out.envelope is not None:
                env = out.envelope
                report.quarantine_count += 1
                report.reason_counts[env.reason] += 1
                if collect_quarantine:
                    report.quarantine.append(env)
                if quarantine_sink is not None:
                    quarantine_sink(env)
                q_key = (env.reason, env.matched_rules, env.failed_invariant, env.shape_detail or env.shape_coarse)
                report._q_summary_counts[q_key] += 1
                if q_key not in report._q_summary_samples:
                    report._q_summary_samples[q_key] = ReservoirSampler(k=3, seed=self.seed)
                report._q_summary_samples[q_key].add(env.raw_snapshot)
            else:
                assert out.case_name is not None
                assert rec_id is not None
                acc = report._buckets.get(out.case_name)
                if acc is None:
                    acc = _BucketAccumulator(seed=self.seed)
                    report._buckets[out.case_name] = acc
                shape_detail = out.shape_detail
                if shape_detail is None and acc.coarse_shapes[out.shape_coarse] < 2:
                    shape_detail = self.spec.adapter.fingerprint_detail(raw)
                acc.record_lazy(
                    out.shape_coarse,
                    shape_detail,
                    lambda r=raw: self.spec.adapter.serialize(r),
                    out.metrics,
                )
                if collect_valid:
                    report.valid[out.case_name].append((raw, out.parsed))
                if valid_sink is not None:
                    valid_sink(out.case_name, raw, out.parsed)
                if valid_record_sink is not None:
                    valid_record_sink(out.case_name, rec_id, raw, out.parsed)
        report.partition_unaccounted = {
            p_name: dict(part.unaccounted)
            for p_name, part in self.spec.partitions.items()
            if getattr(part, 'unaccounted', None)
        }
        return report

    def run(self, records: Iterable[RawT], *, id_fn: Callable[[RawT], str | int] | None = None) -> AuditReport[RawT]:
        return self.run_stream(records, collect_valid=True, collect_quarantine=True, id_fn=id_fn)


def audit(
    records: Iterable[Any],
    rules: dict[str, Callable[[Any], Any]],
    *,
    invariants: dict[str, Sequence[NamedInvariant[Any, Any]]] | None = None,
    skip_rules: Sequence[SkipRule[Any]] = (),
    partitions: dict[str, Any] | None = None,
    exception_reasons: dict[type[Exception], str] | None = None,
    catch_as_no_match: tuple[type[Exception], ...] = (ValueError, TypeError, KeyError),
    adapter: StructureAdapter[Any] | None = None,
    version: str = '0.1.0',
    policy: GatePolicy | None = None,
) -> AuditReport[Any] | tuple[AuditReport[Any], GateDecision]:
    from .adapters import JsonStructureAdapter

    inv_map = invariants or {}
    case_rules = []
    for name, fn in rules.items():

        def _wrap(f: Callable[[Any], Any]) -> Callable[[Any], Any]:
            def _try(raw: Any) -> Any:
                try:
                    return f(raw)
                except catch_as_no_match:
                    return NO_MATCH
            return _try

        case_rules.append(CaseRule(name=name, try_parse=_wrap(fn), invariants=inv_map.get(name, ())))

    spec = DomainSpec(
        name='adhoc',
        version=version,
        adapter=adapter or JsonStructureAdapter(),
        case_rules=case_rules,
        skip_rules=skip_rules,
        exception_reasons=dict(exception_reasons or {}),
        partitions=dict(partitions or {}),
    )
    report = AuditEngine(spec).run(records)
    if policy is not None:
        return (report, report.evaluate_gate(policy))
    return report


def shadow_diff(
    records: Iterable[RawT],
    old_engine: AuditEngine[RawT, Any],
    new_engine: AuditEngine[RawT, Any],
    *,
    id_fn: Callable[[RawT], str | int] | None = None,
) -> dict[str, Any]:
    transitions: Counter[tuple[str, str]] = Counter()
    samples: dict[tuple[str, str], ReservoirSampler[dict[str, Any]]] = {}
    total = 0
    old_rng = random.Random(old_engine.seed)
    new_rng = random.Random(new_engine.seed)
    for idx, raw in enumerate(records):
        total += 1
        id_exc: Exception | None = None
        if id_fn is not None:
            try:
                rec_id: str | int = id_fn(raw)
            except Exception as exc:
                rec_id = f'__row_{idx}__'
                id_exc = exc
        else:
            rec_id = idx
        raw_old = raw if isinstance(raw, (str, bytes, int, float, bool, type(None))) else copy.deepcopy(raw)
        o = old_engine._evaluate_one(raw_old, record_id=rec_id, rng=old_rng, id_error=id_exc)
        n = new_engine._evaluate_one(raw, record_id=rec_id, rng=new_rng, id_error=id_exc)
        key = (o.state, n.state)
        transitions[key] += 1
        if o.state != n.state:
            if key not in samples:
                samples[key] = ReservoirSampler(k=3, seed=new_engine.seed)
            samples[key].add({'id': rec_id, 'shape': n.shape_detail or n.shape_coarse})
    return {
        'total': total,
        'old_version': old_engine.spec.version,
        'new_version': new_engine.spec.version,
        'unchanged': sum(c for (o, n), c in transitions.items() if o == n),
        'changed_transitions': [
            {'from': o, 'to': n, 'count': c, 'samples': samples[o, n].samples}
            for (o, n), c in transitions.most_common()
            if o != n
        ],
    }


def _cohens_d(b_stat: dict[str, float | int], c_stat: dict[str, float | int]) -> float | None:
    n1 = int(b_stat.get('count', 0))
    n2 = int(c_stat.get('count', 0))
    if n1 < 2 or n2 < 2:
        return None
    m1 = float(b_stat.get('mean', 0.0))
    m2 = float(c_stat.get('mean', 0.0))
    s1 = float(b_stat.get('stdev', 0.0))
    s2 = float(c_stat.get('stdev', 0.0))
    pooled_var = ((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / (n1 + n2 - 2)
    if pooled_var <= 0.0:
        return 0.0 if m1 == m2 else math.inf
    return round(abs(m2 - m1) / math.sqrt(pooled_var), 4)


def compare_profiles(
    baseline: RunProfile,
    current: RunProfile,
    *,
    min_bucket_count: int = 20,
) -> dict[str, Any]:
    base_shares = {k: v.get('count', 0) for k, v in baseline.bucket_profiles.items()}
    curr_shares = {k: v.get('count', 0) for k, v in current.bucket_profiles.items()}
    buckets: dict[str, Any] = {}
    for name in sorted(set(baseline.bucket_profiles) | set(current.bucket_profiles)):
        bp = baseline.bucket_profiles.get(name, {})
        cp = current.bucket_profiles.get(name, {})
        b_cnt = bp.get('count', 0)
        c_cnt = cp.get('count', 0)
        comparable = b_cnt >= min_bucket_count and c_cnt >= min_bucket_count
        b_metrics = bp.get('metric_stats', {})
        c_metrics = cp.get('metric_stats', {})
        metric_shifts: dict[str, dict[str, Any]] = {}
        for m_name in sorted(set(b_metrics) & set(c_metrics)):
            bm = b_metrics[m_name]
            cm = c_metrics[m_name]
            metric_shifts[m_name] = {
                'baseline_mean': round(float(bm.get('mean', 0.0)), 4),
                'current_mean': round(float(cm.get('mean', 0.0)), 4),
                'mean_delta': round(float(cm.get('mean', 0.0)) - float(bm.get('mean', 0.0)), 4),
                'cohens_d': _cohens_d(bm, cm),
            }
        buckets[name] = {
            'baseline_count': b_cnt,
            'current_count': c_cnt,
            'comparable': comparable,
            'shape_jsd': jensen_shannon_divergence(
                bp.get('coarse_shape_counts', {}), cp.get('coarse_shape_counts', {})
            ),
            'entropy_delta': round(cp.get('entropy_bits', 0.0) - bp.get('entropy_bits', 0.0), 4),
            'metric_shifts': metric_shifts,
        }
    return {
        'quarantine_reason_jsd': jensen_shannon_divergence(baseline.reason_counts, current.reason_counts),
        'bucket_share_jsd': jensen_shannon_divergence(base_shares, curr_shares),
        'buckets': buckets,
    }