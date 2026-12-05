from __future__ import annotations

import ast
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, Sequence

from gdr.cli import auto_cli

try:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as pv
    import pyarrow.json as pj
    import pyarrow.parquet as pq
except ImportError as exc:
    raise ImportError("gdr.tools.tabular requires PyArrow. Install with: pip install 'gdr[tabular]'") from exc


class TabularError(ValueError):
    pass


class TabularReadError(TabularError):
    pass


DEFAULT_SENTINELS: tuple[str, ...] = (
    '', 'nan', 'none', 'null', '-', '--', '---', '_', 'unknown', 'missing',
    'niet beschikbaar', 'onbekend', '<none>', 'n/a', 'na', 'not reported', '/', '\\',
)
_TRUE_STRINGS = frozenset({'true', 't', 'yes', 'y', '1', '1.0'})
_FALSE_STRINGS = frozenset({'false', 'f', 'no', 'n', '0', '0.0'})
_BOOL_STRINGS = _TRUE_STRINGS | _FALSE_STRINGS

_ARROW_TYPE_MAP: dict[str, pa.DataType] = {
    'int64': pa.int64(),
    'int32': pa.int32(),
    'float64': pa.float64(),
    'float32': pa.float32(),
    'bool': pa.bool_(),
    'date32': pa.date32(),
    'timestamp[us]': pa.timestamp('us'),
    'string': pa.string(),
    'large_string': pa.large_string(),
}


def _infer_format(path: Path, fmt: str | None) -> str:
    if fmt is not None:
        return fmt
    if path.is_dir():
        return 'parquet'
    ext = path.suffix.lower()
    if ext in ('.csv', '.tsv', '.txt'):
        return 'csv'
    if ext in ('.json', '.jsonl', '.ndjson'):
        return 'json'
    if ext in ('.parquet', '.pq'):
        return 'parquet'
    raise TabularError(f"Unsupported format for {path}; specify format='csv'|'json'|'parquet'.")


def read_table(path: str | Path, *, format: str | None = None) -> pa.Table:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'File not found: {p}')
    fmt = _infer_format(p, format)
    if fmt == 'csv':
        delim = '\t' if p.suffix.lower() == '.tsv' else ','
        return pv.read_csv(
            p,
            read_options=pv.ReadOptions(block_size=4 * 1024 * 1024),
            parse_options=pv.ParseOptions(delimiter=delim),
            convert_options=pv.ConvertOptions(strings_can_be_null=True),
        )
    if fmt == 'json':
        with p.open('r', encoding='utf-8') as fh:
            head = fh.read(256).lstrip()
        if not head:
            raise TabularReadError(f'Empty JSON/JSONL file: {p}')
        if head.startswith('['):
            payload = json.loads(p.read_text(encoding='utf-8'))
            if isinstance(payload, list):
                return pa.Table.from_pylist(payload)
            raise TabularReadError(f'JSON root in {p} must be a list of objects.')
        try:
            return pj.read_json(p)
        except Exception as arrow_exc:
            raw_text = p.read_text(encoding='utf-8').strip()
            if not raw_text:
                raise TabularReadError(f'Empty JSON/JSONL file: {p}') from arrow_exc
            if raw_text.lstrip().startswith('['):
                payload = json.loads(raw_text)
                if isinstance(payload, list):
                    return pa.Table.from_pylist(payload)
            try:
                rows = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
                if rows and all(isinstance(r, dict) for r in rows):
                    return pa.Table.from_pylist(rows)
            except json.JSONDecodeError:
                pass
            raise TabularReadError(f'Failed to parse JSON/JSONL file {p}: {arrow_exc}') from arrow_exc
    if fmt == 'parquet':
        return pq.read_table(p)
    raise TabularError(f"Unsupported format {fmt!r}; expected 'csv', 'json', or 'parquet'.")


def write_table(table: pa.Table, path: str | Path, *, format: str | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fmt = _infer_format(p, format)
    if fmt == 'parquet':
        pq.write_table(table, p)
    elif fmt == 'csv':
        delim = '\t' if p.suffix.lower() == '.tsv' else ','
        pv.write_csv(table, p, write_options=pv.WriteOptions(delimiter=delim))
    elif fmt == 'json':
        rows = table.to_pylist()
        if p.suffix.lower() == '.json':
            p.write_text(json.dumps(rows, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
        else:
            with p.open('w', encoding='utf-8') as fh:
                for row in rows:
                    fh.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')
    else:
        raise TabularError(f"Unsupported output format {fmt!r}; expected 'csv', 'json', or 'parquet'.")
    return p


def _is_string_view(dtype: pa.DataType) -> bool:
    return hasattr(pa.types, 'is_string_view') and pa.types.is_string_view(dtype)


def _is_string_like(dtype: pa.DataType) -> bool:
    return pa.types.is_string(dtype) or pa.types.is_large_string(dtype) or _is_string_view(dtype)


def _decode_string_like(
    col: pa.ChunkedArray | pa.Array,
    field: pa.Field,
) -> tuple[pa.ChunkedArray | pa.Array, pa.Field]:
    if pa.types.is_dictionary(field.type) and _is_string_like(field.type.value_type):
        target_type = pa.large_string() if pa.types.is_large_string(field.type.value_type) else pa.string()
        return (col.cast(target_type), field.with_type(target_type))
    if _is_string_view(field.type):
        target_type = pa.string()
        return (col.cast(target_type), field.with_type(target_type))
    return (col, field)


def _clean_string_column(
    col: pa.ChunkedArray | pa.Array,
    field: pa.Field,
    sentinel_array: pa.Array,
    *,
    trim_whitespace: bool = True,
) -> tuple[pa.ChunkedArray | pa.Array, int]:
    working = pc.utf8_trim_whitespace(col) if trim_whitespace else col
    lower = pc.utf8_lower(working)
    mask = pc.fill_null(pc.is_in(lower, value_set=sentinel_array), False)
    hits = int(pc.sum(mask).as_py() or 0)
    if hits > 0:
        return (pc.if_else(mask, pa.scalar(None, type=field.type), working), hits)
    return (working, 0)


def sanitize_sentinels(
    table: pa.Table,
    *,
    sentinels: Sequence[str] = DEFAULT_SENTINELS,
    trim_whitespace: bool = True,
    columns: Sequence[str] | None = None,
) -> pa.Table:
    target_cols: set[str] | None = None
    if columns is not None:
        missing = [c for c in columns if c not in table.column_names]
        if missing:
            raise KeyError(f'Unknown columns for sanitize_sentinels: {missing}')
        target_cols = set(columns)

    lower_sentinels = [s.lower() for s in sentinels]
    sentinel_arrays = {
        pa.string(): pa.array(lower_sentinels, type=pa.string()),
        pa.large_string(): pa.array(lower_sentinels, type=pa.large_string()),
    }
    new_cols: list[pa.ChunkedArray | pa.Array] = []
    new_fields: list[pa.Field] = []
    for i, field in enumerate(table.schema):
        col = table.column(i)
        if target_cols is not None and field.name not in target_cols:
            new_cols.append(col)
            new_fields.append(field)
            continue
        col, field = _decode_string_like(col, field)
        if pa.types.is_floating(field.type):
            nan_mask = pc.fill_null(pc.is_nan(col), False)
            if pc.any(nan_mask).as_py():
                col = pc.if_else(nan_mask, pa.scalar(None, type=field.type), col)
        elif pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
            col, _ = _clean_string_column(
                col, field, sentinel_arrays[field.type], trim_whitespace=trim_whitespace
            )
        new_cols.append(col)
        new_fields.append(field.with_nullable(True))
    return pa.Table.from_arrays(new_cols, schema=pa.schema(new_fields))


@dataclass(frozen=True)
class ColumnProfile:
    name: str
    raw_type: str
    row_count: int
    null_count: int
    sentinel_count: int
    distinct_count: int
    avg_str_len: float | None = None
    max_str_len: int | None = None
    json_rate: float | None = None
    suggested_type: str = 'string'
    blockers: tuple[str, ...] = ()


def _find_cast_blockers(
    arr: pa.ChunkedArray | pa.Array,
    target_type: pa.DataType,
    *,
    max_blockers: int = 5,
    chunk_size: int = 2048,
) -> list[str]:
    blockers: list[str] = []
    seen: set[str] = set()
    n = len(arr)
    for start in range(0, n, chunk_size):
        chunk = arr.slice(start, min(chunk_size, n - start))
        try:
            pc.cast(chunk, target_type)
            continue
        except Exception:
            pass
        for scalar in chunk:
            if not scalar.is_valid:
                continue
            val = scalar.as_py()
            try:
                pc.cast(pa.array([val], type=arr.type), target_type)
            except Exception:
                rep = repr(val)
                if rep not in seen:
                    seen.add(rep)
                    blockers.append(rep)
                    if len(blockers) >= max_blockers:
                        return blockers
    return blockers


def _json_sample_rate(arr: pa.ChunkedArray | pa.Array, sample_size: int = 200) -> float:
    non_null = pc.filter(arr, pc.is_valid(arr)).slice(0, sample_size)
    sampled = 0
    hits = 0
    for scalar in non_null:
        val = scalar.as_py()
        if not isinstance(val, str):
            continue
        sampled += 1
        s = val.strip()
        if (s.startswith('{') and s.endswith('}')) or (s.startswith('[') and s.endswith(']')):
            try:
                if isinstance(json.loads(s), (dict, list)):
                    hits += 1
            except Exception:
                try:
                    if isinstance(ast.literal_eval(s), (dict, list)):
                        hits += 1
                except Exception:
                    pass
    return round(hits / sampled, 3) if sampled else 0.0


def profile_table(table: pa.Table, *, sentinels: Sequence[str] = DEFAULT_SENTINELS) -> list[ColumnProfile]:
    profiles: list[ColumnProfile] = []
    lower_sentinels = [s.lower() for s in sentinels]
    sentinel_sets = {
        pa.string(): pa.array(lower_sentinels, type=pa.string()),
        pa.large_string(): pa.array(lower_sentinels, type=pa.large_string()),
    }
    for i, field in enumerate(table.schema):
        col = table.column(i)
        raw_type_str = str(field.type)
        col, field = _decode_string_like(col, field)
        n_rows = len(col)
        n_null = col.null_count
        sentinel_hits = 0
        avg_len: float | None = None
        max_len: int | None = None
        json_rate: float | None = None
        suggested = raw_type_str
        blockers: list[str] = []

        if pa.types.is_null(field.type) or n_rows == n_null:
            n_unique = 0
            suggested = 'all_null'
        elif pa.types.is_string(field.type) or pa.types.is_large_string(field.type):
            clean, sentinel_hits = _clean_string_column(
                col, field, sentinel_sets[field.type], trim_whitespace=True
            )
            non_null = len(clean) - clean.null_count
            if non_null == 0:
                n_unique = 0
                suggested = 'all_null'
            else:
                n_unique = int(pc.count_distinct(clean).as_py() or 0)
                lengths = pc.utf8_length(clean)
                avg_len = round(float(pc.mean(lengths).as_py() or 0.0), 1)
                max_len = int(pc.max(lengths).as_py() or 0)
                json_rate = _json_sample_rate(clean)
                if json_rate >= 0.9:
                    suggested = 'json_struct_or_list'
                else:
                    uniq_sample = (
                        {
                            str(v.as_py()).lower()
                            for v in pc.unique(clean.slice(0, min(50000, len(clean))))
                            if v.is_valid
                        }
                        if n_unique <= 20
                        else set()
                    )
                    if uniq_sample and uniq_sample.issubset(_BOOL_STRINGS):
                        suggested = 'bool'
                    else:
                        for label, target in (
                            ('int64', pa.int64()),
                            ('float64', pa.float64()),
                            ('date32', pa.date32()),
                            ('timestamp[us]', pa.timestamp('us')),
                        ):
                            try:
                                pc.cast(clean, target)
                                if label in ('int64', 'float64') and bool(
                                    pc.any(pc.match_substring_regex(clean, '^0[0-9]')).as_py()
                                ):
                                    suggested = 'string (leading-zero preserved)'
                                else:
                                    suggested = label
                                break
                            except Exception:
                                continue
                        else:
                            suggested = 'string'
                            blockers = _find_cast_blockers(clean, pa.float64())
        elif pa.types.is_nested(field.type):
            n_unique = -1
        else:
            try:
                n_unique = int(pc.count_distinct(col).as_py() or 0)
            except pa.ArrowNotImplementedError:
                n_unique = -1

        profiles.append(
            ColumnProfile(
                name=field.name,
                raw_type=raw_type_str,
                row_count=n_rows,
                null_count=n_null,
                sentinel_count=sentinel_hits,
                distinct_count=n_unique,
                avg_str_len=avg_len,
                max_str_len=max_len,
                json_rate=json_rate,
                suggested_type=suggested,
                blockers=tuple(blockers),
            )
        )
    return profiles


def suggest_schema(profiles: Sequence[ColumnProfile]) -> pa.Schema:
    fields: list[pa.Field] = []
    for p in profiles:
        if p.suggested_type in _ARROW_TYPE_MAP:
            dtype = _ARROW_TYPE_MAP[p.suggested_type]
        elif p.suggested_type in ('string (leading-zero preserved)', 'json_struct_or_list', 'all_null'):
            dtype = pa.string()
        elif p.raw_type in _ARROW_TYPE_MAP:
            dtype = _ARROW_TYPE_MAP[p.raw_type]
        else:
            dtype = pa.string()
        fields.append(pa.field(p.name, dtype, nullable=True))
    return pa.schema(fields)


def cast_table(
    table: pa.Table,
    schema: pa.Schema,
    *,
    clean_sentinels: bool = True,
    sentinels: Sequence[str] = DEFAULT_SENTINELS,
    safe: bool = True,
) -> pa.Table:
    working = sanitize_sentinels(table, sentinels=sentinels) if clean_sentinels else table
    missing = [f.name for f in schema if f.name not in working.column_names]
    if missing:
        raise KeyError(f'Missing required columns for schema cast: {missing}')
    reordered = working.select([f.name for f in schema])
    return reordered.cast(schema, safe=safe)


def deduplicate_table(
    table: pa.Table,
    keys: Sequence[str],
    *,
    null_behavior: Literal['preserve', 'drop', 'collapse'] = 'preserve',
) -> pa.Table:
    if null_behavior not in ('preserve', 'drop', 'collapse'):
        raise ValueError(f"Unsupported null_behavior {null_behavior!r}; expected 'preserve', 'drop', or 'collapse'.")
    if len(table) == 0 or not keys:
        return table
    for k in keys:
        if k not in table.column_names:
            raise KeyError(f'Deduplication key {k!r} not in table columns.')
        if pa.types.is_nested(table.schema.field(k).type):
            raise ValueError(f'Cannot deduplicate on nested column {k!r}.')

    idx_col = '__audit_row_idx__'
    while idx_col in table.column_names:
        idx_col = f'_{idx_col}'
    idx_min_col = f'{idx_col}_min'
    all_idx = pa.array(range(len(table)), type=pa.int64())

    if null_behavior == 'collapse':
        temp = table.select(list(keys)).append_column(idx_col, all_idx)
        keep = temp.group_by(list(keys)).aggregate([(idx_col, 'min')]).column(idx_min_col)
        return table.take(pc.take(keep, pc.sort_indices(keep)))

    valid_mask: pa.ChunkedArray | None = None
    for k in keys:
        nn = pc.is_valid(table.column(k))
        valid_mask = nn if valid_mask is None else pc.and_(valid_mask, nn)
    assert valid_mask is not None
    valid_idx = pc.filter(all_idx, valid_mask)
    null_idx = pc.filter(all_idx, pc.invert(valid_mask))

    kept_parts: list[pa.Array] = []
    if len(valid_idx) > 0:
        non_null_keys = table.select(list(keys)).take(valid_idx).append_column(idx_col, valid_idx)
        grouped = non_null_keys.group_by(list(keys)).aggregate([(idx_col, 'min')])
        kept_parts.append(grouped.column(idx_min_col).combine_chunks())
    if null_behavior == 'preserve' and len(null_idx) > 0:
        kept_parts.append(null_idx.combine_chunks() if isinstance(null_idx, pa.ChunkedArray) else null_idx)
    if not kept_parts:
        return table.slice(0, 0)
    combined = pa.concat_arrays(kept_parts)
    return table.take(pc.take(combined, pc.sort_indices(combined)))


def profile(
    path: Annotated[Path, 'Input dataset (.parquet, .csv, .tsv, .json, .jsonl)'],
    /,
    format: Annotated[Literal['csv', 'json', 'parquet'] | None, 'Override input format'] = None,
    json_out: Annotated[bool, 'Print full ColumnProfile list as JSON'] = False,
    emit_schema: Annotated[bool, 'Print suggested {column: type} JSON schema'] = False,
) -> None:
    tbl = read_table(path, format=format)
    profs = profile_table(tbl)
    if emit_schema:
        schema = suggest_schema(profs)
        print(json.dumps({f.name: str(f.type) for f in schema}, indent=2, ensure_ascii=False))
        return
    if json_out:
        print(json.dumps([asdict(p) for p in profs], indent=2, ensure_ascii=False))
        return
    print(f'File: {path} | Rows: {tbl.num_rows} | Columns: {tbl.num_columns}')
    print(f"{'COLUMN':<22} {'RAW':<12} {'SUGGESTED':<30} {'NULLS':<7} {'SENT':<6} {'UNIQ':<7} {'AVG_LEN':<8} {'BLOCKERS'}")
    print('-' * 110)
    for p in profs:
        avg_s = f'{p.avg_str_len:.1f}' if p.avg_str_len is not None else '-'
        blk_s = ', '.join(p.blockers[:2]) if p.blockers else '-'
        print(f'{p.name[:21]:<22} {p.raw_type[:11]:<12} {p.suggested_type[:29]:<30} {p.null_count:<7} {p.sentinel_count:<6} {p.distinct_count:<7} {avg_s:<8} {blk_s}')


def sanitize(
    path: Annotated[Path, 'Input dataset (.parquet, .csv, .tsv, .json, .jsonl)'],
    /,
    out: Annotated[Path | None, 'Output path (defaults to <stem>_clean.<ext>)'] = None,
    trim_whitespace: Annotated[bool, 'Trim surrounding whitespace on string columns'] = True,
    columns: Annotated[list[str] | None, 'Restrict sanitization to specific column names'] = None,
) -> None:
    tbl = read_table(path)
    clean = sanitize_sentinels(tbl, trim_whitespace=trim_whitespace, columns=columns)
    target = out or path.with_name(f"{path.stem}_clean{path.suffix or '.parquet'}")
    written = write_table(clean, target)
    print(f'Sanitized {tbl.num_rows} rows -> {written}')


def cast(
    path: Annotated[Path, 'Input dataset (.parquet, .csv, .tsv, .json, .jsonl)'],
    /,
    schema_file: Annotated[Path | None, 'JSON mapping {column: arrow_type}; auto-inferred via profile_table if omitted'] = None,
    out: Annotated[Path | None, 'Output path (defaults to <stem>_cast.parquet)'] = None,
    clean_sentinels: Annotated[bool, 'Normalize sentinel values to null before casting'] = True,
    safe: Annotated[bool, 'Fail on overflow/lossy casts'] = True,
) -> None:
    tbl = read_table(path)
    if schema_file is not None:
        raw_map = json.loads(schema_file.read_text(encoding='utf-8'))
        if not isinstance(raw_map, dict):
            raise TabularError(f'Schema file {schema_file} must contain a JSON object {{col: type}}.')
        fields = []
        for col_name, type_name in raw_map.items():
            if type_name not in _ARROW_TYPE_MAP:
                raise TabularError(f'Unsupported Arrow type {type_name!r} for {col_name!r}; supported: {sorted(_ARROW_TYPE_MAP)}')
            fields.append(pa.field(col_name, _ARROW_TYPE_MAP[type_name], nullable=True))
        schema = pa.schema(fields)
    else:
        schema = suggest_schema(profile_table(tbl))
    casted = cast_table(tbl, schema, clean_sentinels=clean_sentinels, safe=safe)
    target = out or path.with_name(f'{path.stem}_cast.parquet')
    written = write_table(casted, target)
    print(f'Cast {tbl.num_rows} rows ({len(schema)} columns) -> {written}')


def dedup(
    path: Annotated[Path, 'Input dataset (.parquet, .csv, .tsv, .json, .jsonl)'],
    /,
    keys: Annotated[list[str], 'Column name(s) to deduplicate on'],
    out: Annotated[Path | None, 'Output path (defaults to <stem>_dedup.<ext>)'] = None,
    null_behavior: Annotated[Literal['preserve', 'drop', 'collapse'], 'How to handle rows with null keys'] = 'preserve',
) -> None:
    tbl = read_table(path)
    deduped = deduplicate_table(tbl, keys, null_behavior=null_behavior)
    target = out or path.with_name(f"{path.stem}_dedup{path.suffix or '.parquet'}")
    written = write_table(deduped, target)
    print(f'Deduplicated {tbl.num_rows} -> {deduped.num_rows} rows -> {written}')


def main() -> None:
    auto_cli([profile, sanitize, cast, dedup], prog='gdr-table')


if __name__ == '__main__':
    main()