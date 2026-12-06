from __future__ import annotations

import csv
import json
import logging
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

from gdr.cli import json_default
from gdr.logger import get_logger
from gdr.paths import latest_artifact, outputs_dir
from gdr.workflow import active_session

from .contracts import DomainSpec, GatePolicy
from .diagnostics import render_diagnostics_markdown, write_shadow_markdown
from .engine import AuditEngine, AuditReport, GateDecision, RunProfile, shadow_diff


def load_records_from_path(data_path: Path, *, limit: int | None = None) -> Iterable[dict[str, Any]]:
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f'Data file not found: {path}')
    suffix = path.suffix.lower()

    def _iter() -> Iterable[dict[str, Any]]:
        if suffix in ('.csv', '.tsv'):
            delim = '\t' if suffix == '.tsv' else ','
            with path.open('r', encoding='utf-8', newline='') as fh:
                yield from csv.DictReader(fh, delimiter=delim)
        elif suffix in ('.jsonl', '.ndjson'):
            with path.open('r', encoding='utf-8') as fh:
                for line in fh:
                    if line.strip():
                        yield json.loads(line)
        elif suffix == '.json':
            with path.open('r', encoding='utf-8') as fh:
                first_non_empty = ''
                for line in fh:
                    if line.strip():
                        first_non_empty = line.strip()
                        break
                if not first_non_empty:
                    return
                if first_non_empty.startswith('['):
                    payload = json.loads(path.read_text(encoding='utf-8'))
                    if not isinstance(payload, list):
                        raise ValueError('JSON root must be a list of objects.')
                    yield from payload
                    return
                try:
                    first_obj = json.loads(first_non_empty)
                except json.JSONDecodeError:
                    payload = json.loads(path.read_text(encoding='utf-8'))
                    if isinstance(payload, list):
                        yield from payload
                        return
                    if isinstance(payload, dict):
                        yield payload
                        return
                    raise ValueError('JSON root must be a list of objects or JSONL.')
                if isinstance(first_obj, dict):
                    yield first_obj
                    for line in fh:
                        if line.strip():
                            yield json.loads(line)
                elif isinstance(first_obj, list):
                    yield from first_obj
                else:
                    raise ValueError('JSON root must be a list of objects or JSONL.')
        elif suffix in ('.parquet', '.pq'):
            try:
                import pyarrow.parquet as pq
            except ImportError as exc:
                raise ImportError("Reading Parquet files requires PyArrow. Install with: pip install 'gdr[tabular]'") from exc
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=1024):
                yield from batch.to_pylist()
        else:
            raise ValueError(f'Unsupported file extension {suffix!r}')

    it = _iter()
    if limit is not None:
        for idx, item in enumerate(it):
            if idx >= limit:
                break
            yield item
    else:
        yield from it


def load_quarantine_ids(quarantine_file: Path) -> set[str | int]:
    ids: set[str | int] = set()
    with Path(quarantine_file).open('r', encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            env = json.loads(line)
            rec_id = env.get('record_id')
            if rec_id is not None:
                ids.add(rec_id)
    return ids


def execute_spec(
    spec: DomainSpec[Any, Any],
    records: Iterable[Any],
    *,
    data_label: str = '<stream>',
    out_dir: Path | None = None,
    baseline: Path | str | RunProfile | None = None,
    policy: GatePolicy | None = None,
    id_fn: Callable[[Any], str | int] | None = None,
    save_valid: bool = False,
    valid_format: Literal['jsonl', 'parquet'] = 'jsonl',
    strict_gate: bool = False,
    valid_hook: Callable[[str, str | int, Any, Any], None] | None = None,
    logger: logging.Logger | None = None,
    detail_sample_rate: float = 0.05,
    tier2_trigger: Callable[[Any, Any, dict[str, float | int]], bool] | None = None,
    seed: int = 42,
    id_error_policy: Literal['quarantine', 'raise'] = 'quarantine',
) -> tuple[AuditReport[Any], GateDecision, Path]:
    if valid_format not in ('jsonl', 'parquet'):
        raise ValueError(f"Unsupported valid_format {valid_format!r}; expected 'jsonl' or 'parquet'.")

    session = active_session()
    if out_dir is not None:
        resolved_out = Path(out_dir).resolve()
    elif session is not None:
        resolved_out = session.out_dir
    else:
        run_tag = f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        resolved_out = (outputs_dir(f'audit.{spec.name}') / run_tag).resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)

    if logger is None:
        if session is not None and session.logger is not None:
            logger = session.logger
        else:
            logger, _ = get_logger(name=f'audit.{spec.name}', log_dir=resolved_out, filename='audit')

    engine = AuditEngine(
        spec,
        detail_sample_rate=detail_sample_rate,
        tier2_trigger=tier2_trigger,
        seed=seed,
        id_error_policy=id_error_policy,
    )
    q_path = resolved_out / 'quarantine.jsonl'
    v_path = resolved_out / ('valid.parquet' if valid_format == 'parquet' else 'valid.jsonl')
    valid_rows_buffer: list[dict[str, Any]] = []

    with q_path.open('w', encoding='utf-8') as q_fh:
        v_fh = v_path.open('w', encoding='utf-8') if save_valid and valid_format == 'jsonl' else None
        try:

            def _on_valid(case: str, rec_id: str | int, raw: Any, parsed: Any) -> None:
                if save_valid:
                    payload = {'id': rec_id, 'case': case, 'parsed': parsed}
                    if valid_format == 'parquet':
                        valid_rows_buffer.append(
                            json.loads(json.dumps(payload, ensure_ascii=False, default=json_default))
                        )
                    elif v_fh is not None:
                        v_fh.write(json.dumps(payload, ensure_ascii=False, default=json_default) + '\n')
                if valid_hook is not None:
                    valid_hook(case, rec_id, raw, parsed)

            report = engine.run_stream(
                records,
                id_fn=id_fn,
                quarantine_sink=lambda env: q_fh.write(
                    json.dumps(asdict(env), ensure_ascii=False, default=json_default) + '\n'
                ),
                valid_record_sink=_on_valid if save_valid or valid_hook is not None else None,
                collect_valid=False,
                collect_quarantine=False,
            )
        finally:
            if v_fh is not None:
                v_fh.close()

    if save_valid and valid_format == 'parquet':
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ImportError("valid_format='parquet' requires PyArrow. Install with: pip install 'gdr[tabular]'") from exc
        if valid_rows_buffer:
            tbl = pa.Table.from_pylist(valid_rows_buffer)
        else:
            tbl = pa.table({
                'id': pa.array([], type=pa.string()),
                'case': pa.array([], type=pa.string()),
                'parsed': pa.array([], type=pa.string()),
            })
        pq.write_table(tbl, v_path)

    base_prof: RunProfile | None = None
    if isinstance(baseline, RunProfile):
        base_prof = baseline
    elif baseline is not None and str(baseline) == 'latest':
        latest_prof = latest_artifact(f'audit.{spec.name}', 'profile')
        base_prof = RunProfile.from_json(latest_prof.read_text(encoding='utf-8'))
    elif baseline is not None:
        base_prof = RunProfile.from_json(Path(baseline).read_text(encoding='utf-8'))

    gate_policy = policy or GatePolicy()
    decision = report.evaluate_gate(gate_policy, baseline=base_prof)
    diag_path = resolved_out / 'diagnostics.md'
    diag_path.write_text(
        render_diagnostics_markdown(
            report,
            decision,
            data_label=data_label,
            partitions=spec.partitions,
            baseline=base_prof,
        ),
        encoding='utf-8',
    )
    profile_path = resolved_out / 'profile.json'
    profile_path.write_text(report.to_run_profile().to_json(), encoding='utf-8')

    if session is not None:
        session.register_artifact('diagnostics', diag_path)
        session.register_artifact('profile', profile_path)
        session.register_artifact('quarantine', q_path)
        if save_valid:
            session.register_artifact('valid', v_path)
        session.record_metrics(
            f'audit.{spec.name}',
            {
                'version': spec.version,
                'total': report.total_count,
                'excluded': report.excluded_count,
                'valid': report.valid_count,
                'quarantined': report.quarantine_count,
                'gate_passed': decision.passed,
                'violations': decision.violations,
            },
        )
    logger.info(
        '[%s v%s] total=%d, excluded=%d, valid=%d, quarantined=%d | report -> %s',
        spec.name,
        spec.version,
        report.total_count,
        report.excluded_count,
        report.valid_count,
        report.quarantine_count,
        diag_path,
    )
    if not decision.passed:
        msg = f'Gate FAILED: {decision.violations}'
        if strict_gate:
            logger.critical(msg)
            raise RuntimeError(msg)
        logger.warning(msg)
    return (report, decision, resolved_out)


def audit_table(
    spec: DomainSpec[Any, Any],
    table: Any,
    *,
    clean_sentinels: bool = True,
    batch_size: int = 1024,
    limit: int | None = None,
    data_label: str = '<pyarrow.Table>',
    **execute_kwargs: Any,
) -> tuple[AuditReport[Any], GateDecision, Path]:
    if clean_sentinels:
        from gdr.tools.tabular import sanitize_sentinels

        table = sanitize_sentinels(table)

    def _iter_rows() -> Iterable[dict[str, Any]]:
        yielded = 0
        for batch in table.to_batches(max_chunksize=batch_size):
            for row in batch.to_pylist():
                if limit is not None and yielded >= limit:
                    return
                yielded += 1
                yield row

    return execute_spec(spec, _iter_rows(), data_label=data_label, **execute_kwargs)


def run_shadow(
    records: Iterable[Any],
    old_spec: DomainSpec[Any, Any],
    new_spec: DomainSpec[Any, Any],
    *,
    id_fn: Callable[[Any], str | int] | None = None,
    out_file: Path | None = None,
) -> dict[str, Any]:
    diff = shadow_diff(records, AuditEngine(old_spec), AuditEngine(new_spec), id_fn=id_fn)
    if out_file is not None:
        write_shadow_markdown(diff, Path(out_file))
    return diff