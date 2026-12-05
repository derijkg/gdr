from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from .engine import AuditReport, GateDecision, RunProfile, compare_profiles


def _md_inline(val: Any, limit: int = 350) -> str:
    s = json.dumps(val, ensure_ascii=False, default=str) if not isinstance(val, str) else val
    s = s.replace('\r', ' ').replace('\n', ' ').replace('`', "'")
    if len(s) > limit:
        return f'{s[:limit]}...'
    return s


def render_diagnostics_markdown(
    report: AuditReport[Any],
    decision: GateDecision,
    *,
    data_label: str,
    partitions: dict[str, Any] | None = None,
    baseline: RunProfile | None = None,
    max_clusters: int = 20,
) -> str:
    lines: list[str] = []
    status = 'PASSED' if decision.passed else 'FAILED'
    lines.append(f'# Audit Diagnostics: `{report.spec_name}` (v{report.rule_version})')
    lines.append('')
    lines.append(f'- **Data:** `{data_label}`')
    lines.append(f'- **Gate Status:** **{status}**')
    if decision.violations:
        for v in decision.violations:
            lines.append(f'  - Violation: `{v}`')
    lines.append(
        f'- **Counts:** total=`{report.total_count}` | excluded=`{report.excluded_count}` '
        f'| evaluated=`{report.evaluated_count}` | valid=`{report.valid_count}` | quarantined=`{report.quarantine_count}`'
    )
    if report.excluded_counts:
        lines.append(f'- **Excluded Breakdown:** `{dict(report.excluded_counts)}`')
    if report.suppressed_rule_errors:
        lines.append(f'- **Suppressed Rule Errors (matched another rule):** `{dict(report.suppressed_rule_errors)}`')
    lines.append('')
    q_sum = report.quarantine_summary()
    lines.append(f'## 1. Quarantine Clusters ({len(q_sum)} distinct patterns)')
    if not q_sum:
        lines.append('_Zero quarantined records._')
    else:
        for (i, entry) in enumerate(q_sum[:max_clusters], start=1):
            inv = f" | invariant=`{entry['failed_invariant']}`" if entry['failed_invariant'] else ''
            rules = f" | matched={entry['matched_rules']}" if entry['matched_rules'] else ''
            lines.append(
                f"{i}. **[{entry['count']}x]** `{entry['reason']}`{inv}{rules}  \n"
                f"   Shape: `{_md_inline(entry['shape'], 250)}`  \n"
                f"   Samples: `{_md_inline(entry['samples'], 400)}`"
            )
    lines.append('')
    profiles = report.bucket_profiles()
    lines.append('## 2. Accepted Bucket Purity (`Is X really X?`)')
    if not profiles:
        lines.append('_No valid records accepted._')
    for (case_name, prof) in profiles.items():
        warn = ' **[HETEROGENEOUS WARNING]**' if prof['heterogeneous_warning'] else ''
        lines.append(f"### `{case_name}` (n={prof['count']}){warn}")
        lines.append(f"- Entropy: `{prof['entropy_bits']} bits` | Minority mass: `{prof['minority_mass']:.2%}`")
        if prof['metric_stats']:
            lines.append(f"- Metrics: `{json.dumps(prof['metric_stats'])}`")
        lines.append('- Shapes:')
        for sh in prof['coarse_shapes'][:10]:
            ex = _md_inline(sh['samples'][:2], 220)
            lines.append(f"  - `{sh['pct']:>5.1f}%` ({sh['count']}): `{_md_inline(sh['shape'], 200)}` -> `{ex}`")
        lines.append('')
    unacc = report.partition_unaccounted or {
        p_name: dict(part.unaccounted.most_common())
        for (p_name, part) in (partitions or {}).items()
        if getattr(part, 'unaccounted', None)
    }
    if unacc or partitions:
        lines.append('## 3. Unaccounted Partition Vocabulary')
        if not unacc:
            lines.append('_All encountered vocabulary items accounted for._')
        else:
            for (p_name, counts) in unacc.items():
                lines.append(f'- `{p_name}`: `{counts}`')
        lines.append('')
    if baseline is not None:
        drift = compare_profiles(baseline, report.to_run_profile())
        lines.append(f'## 4. Drift vs Baseline (v{baseline.rule_version})')
        lines.append(
            f"- Quarantine reason JSD: `{drift['quarantine_reason_jsd']}` | Bucket share JSD: `{drift['bucket_share_jsd']}`"
        )
        for (b_name, b_drift) in drift['buckets'].items():
            tag = '' if b_drift['comparable'] else ' _(low-n)_'
            lines.append(
                f"- `{b_name}`{tag}: shape_jsd=`{b_drift['shape_jsd']}`, "
                f"entropy_delta=`{b_drift['entropy_delta']}`, "
                f"count=`{b_drift['baseline_count']} -> {b_drift['current_count']}`"
            )
            notable_shifts = {
                m: s
                for (m, s) in b_drift.get('metric_shifts', {}).items()
                if s.get('cohens_d') is not None and s['cohens_d'] >= 0.5
            }
            if notable_shifts:
                summary = ', '.join(
                    f"{m}: {s['baseline_mean']}->{s['current_mean']} (d={s['cohens_d']})"
                    for (m, s) in list(notable_shifts.items())[:5]
                )
                lines.append(f'  - Notable metric shifts: `{summary}`')
        lines.append('')
    return '\n'.join(lines)


def write_shadow_markdown(diff: dict[str, Any], path: Path) -> None:
    lines = [
        f"# Shadow Diff: `v{diff['old_version']}` -> `v{diff['new_version']}`",
        f"- Total compared: `{diff['total']}` | Unchanged: `{diff['unchanged']}`",
        '',
        '## State Transitions',
    ]
    if not diff['changed_transitions']:
        lines.append('_No state transitions._')
    for tr in diff['changed_transitions']:
        lines.append(f"- **`{tr['from']}` -> `{tr['to']}`**: `{tr['count']}` records")
        lines.append(f"  - Samples: `{_md_inline(tr['samples'], 350)}`")
    path.write_text('\n'.join(lines), encoding='utf-8')