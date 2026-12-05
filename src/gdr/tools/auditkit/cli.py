from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import math
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any, Iterable, Literal

from gdr.cli import auto_cli
from gdr.workflow import RunSession, active_session

from .contracts import DomainSpec, GatePolicy
from .engine import RunProfile, compare_profiles
from .runner import execute_spec, load_records_from_path, run_shadow


def _sanitize_json_floats(obj: Any) -> Any:
    if isinstance(obj, float) and not math.isfinite(obj):
        return 'inf' if obj > 0 else '-inf' if obj < 0 else 'nan'
    if isinstance(obj, dict):
        return {k: _sanitize_json_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_floats(v) for v in obj]
    return obj


def _load_spec_module(spec_ref: str) -> tuple[Any, DomainSpec[Any, Any]]:
    if '.py:' in spec_ref:
        file_part, attr_name = spec_ref.rsplit(':', 1)
    else:
        file_part, attr_name = (spec_ref, 'SPEC')
    path = Path(file_part).resolve()
    if not path.exists():
        raise FileNotFoundError(f'Spec file not found: {path}')
    path_hash = hashlib.sha1(str(path).encode('utf-8')).hexdigest()[:8]
    mod_name = f'_auditkit_spec_{path.stem}_{path_hash}'
    spec_loader = importlib.util.spec_from_file_location(mod_name, path)
    if spec_loader is None or spec_loader.loader is None:
        raise ImportError(f'Cannot import spec from {path}')
    module = importlib.util.module_from_spec(spec_loader)
    sys.modules[mod_name] = module
    spec_loader.loader.exec_module(module)
    if not hasattr(module, attr_name):
        raise AttributeError(f'{path} has no attribute {attr_name!r}')
    domain_spec = getattr(module, attr_name)
    if callable(domain_spec) and not isinstance(domain_spec, DomainSpec):
        domain_spec = domain_spec()
    return (module, domain_spec)


def _resolve_records(module: Any, data: Path | None, limit: int | None) -> tuple[Iterable[Any], str]:
    target_path = data or getattr(module, 'DEFAULT_DATA', None)
    if hasattr(module, 'load_data'):
        sig = inspect.signature(module.load_data)
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(pos_params) == 0:
            records = module.load_data()
        else:
            records = module.load_data(Path(target_path) if target_path else None)
        label = str(target_path or f'{module.__file__}:load_data()')
        if limit is not None:

            def _limited(it: Iterable[Any]) -> Iterable[Any]:
                for idx, item in enumerate(it):
                    if idx >= limit:
                        break
                    yield item

            records = _limited(records)
        return (records, label)
    if target_path is None:
        raise ValueError('Pass --data <path> or define DEFAULT_DATA / load_data in the spec file.')
    p = Path(target_path)
    return (load_records_from_path(p, limit=limit), str(p))


def run(
    spec: Annotated[str, 'Path to spec.py (or spec.py:ATTR)'],
    /,
    data: Annotated[Path | None, 'Input data file (.csv, .tsv, .jsonl, .json, .parquet)'] = None,
    out_dir: Annotated[Path | None, 'Override output directory'] = None,
    baseline: Annotated[str | None, "Baseline profile.json path or 'latest' for drift checks"] = None,
    limit: Annotated[int | None, 'Limit number of evaluated records'] = None,
    max_quarantine_rate: Annotated[float | None, 'Override policy.max_quarantine_rate'] = None,
    policy: GatePolicy = GatePolicy(),
    save_valid: Annotated[bool, 'Write accepted records to valid.jsonl or valid.parquet'] = False,
    valid_format: Annotated[Literal['jsonl', 'parquet'], 'Output format for --save-valid'] = 'jsonl',
    strict_gate: Annotated[bool, 'Raise RuntimeError and exit non-zero on gate failure'] = False,
    track: Annotated[bool, 'Record run in gdr RunSession (manifest.json, logs, latest)'] = True,
) -> None:
    module, domain_spec = _load_spec_module(spec)
    records, data_label = _resolve_records(module, data, limit)
    id_fn = getattr(module, 'get_id', None)
    resolved_out = out_dir or (Path(module.DEFAULT_OUT_DIR) if hasattr(module, 'DEFAULT_OUT_DIR') else None)

    module_policy = getattr(module, 'POLICY', None)
    effective_policy = module_policy if isinstance(module_policy, GatePolicy) and policy == GatePolicy() else policy
    if max_quarantine_rate is not None:
        effective_policy = replace(effective_policy, max_quarantine_rate=max_quarantine_rate)

    if track and active_session() is None:
        params = {
            'spec': spec,
            'data': data_label,
            'baseline': baseline,
            'limit': limit,
            'policy': effective_policy,
            'save_valid': save_valid,
            'valid_format': valid_format,
            'strict_gate': strict_gate,
        }
        with RunSession(f'audit.{domain_spec.name}', params=params, out_dir=resolved_out):
            execute_spec(
                domain_spec,
                records,
                data_label=data_label,
                out_dir=resolved_out,
                baseline=baseline,
                policy=effective_policy,
                id_fn=id_fn,
                save_valid=save_valid,
                valid_format=valid_format,
                strict_gate=strict_gate,
            )
    else:
        execute_spec(
            domain_spec,
            records,
            data_label=data_label,
            out_dir=resolved_out,
            baseline=baseline,
            policy=effective_policy,
            id_fn=id_fn,
            save_valid=save_valid,
            valid_format=valid_format,
            strict_gate=strict_gate,
        )


def shadow(
    old_spec: Annotated[str, 'Baseline spec.py (or spec.py:ATTR)'],
    new_spec: Annotated[str, 'Candidate spec.py (or spec.py:ATTR)'],
    /,
    data: Annotated[Path | None, 'Input data file'] = None,
    limit: Annotated[int | None, 'Limit number of compared records'] = None,
    out_file: Annotated[Path | None, 'Optional markdown output path for shadow diff'] = None,
) -> None:
    old_mod, old_dom = _load_spec_module(old_spec)
    new_mod, new_dom = _load_spec_module(new_spec)
    records, _ = _resolve_records(new_mod, data, limit)
    id_fn = getattr(new_mod, 'get_id', getattr(old_mod, 'get_id', None))
    diff = run_shadow(records, old_dom, new_dom, id_fn=id_fn, out_file=out_file)
    print(json.dumps(diff, indent=2, ensure_ascii=False, default=str))


def drift(
    baseline: Annotated[Path, 'Baseline profile.json'],
    current: Annotated[Path, 'Current profile.json'],
    /,
) -> None:
    b = RunProfile.from_json(baseline.read_text(encoding='utf-8'))
    c = RunProfile.from_json(current.read_text(encoding='utf-8'))
    result = _sanitize_json_floats(compare_profiles(b, c))
    print(json.dumps(result, indent=2, ensure_ascii=False))


def triage(
    quarantine_file: Annotated[Path, 'Path to quarantine.jsonl'],
    /,
    reason: Annotated[str | None, 'Filter by quarantine reason (e.g. UNMATCHED, INVARIANT_FAILED)'] = None,
    limit: Annotated[int, 'Maximum clusters to display'] = 20,
) -> None:
    q_path = Path(quarantine_file)
    if not q_path.is_file():
        raise FileNotFoundError(f'Quarantine file not found: {q_path}')
    counts: Counter[tuple[str, str | None, str]] = Counter()
    sample_ids: dict[tuple[str, str | None, str], list[Any]] = {}
    with q_path.open('r', encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            env = json.loads(line)
            r = str(env.get('reason', '?'))
            if reason and r != reason:
                continue
            inv = env.get('failed_invariant')
            shape = str(env.get('shape_coarse', ''))
            key = (r, inv, shape)
            counts[key] += 1
            ids = sample_ids.setdefault(key, [])
            if len(ids) < 5:
                ids.append(env.get('record_id'))
    clusters = [
        {
            'count': cnt,
            'reason': r,
            'failed_invariant': inv,
            'shape_coarse': shape,
            'sample_ids': sample_ids[(r, inv, shape)],
        }
        for (r, inv, shape), cnt in counts.most_common(limit)
    ]
    print(json.dumps(clusters, indent=2, ensure_ascii=False))


def inspect_item(
    quarantine_file: Annotated[Path, 'Path to quarantine.jsonl'],
    item_id: Annotated[str, 'record_id to inspect'],
    /,
) -> None:
    q_path = Path(quarantine_file)
    if not q_path.is_file():
        raise FileNotFoundError(f'Quarantine file not found: {q_path}')
    with q_path.open('r', encoding='utf-8') as fh:
        for line in fh:
            if not line.strip():
                continue
            env = json.loads(line)
            if str(env.get('record_id')) == item_id:
                print(json.dumps(env, indent=2, ensure_ascii=False))
                return
    raise KeyError(f'record_id {item_id!r} not found in {quarantine_file}')


def main() -> None:
    auto_cli([run, shadow, drift, triage, inspect_item], prog='gdr-audit')


if __name__ == '__main__':
    main()