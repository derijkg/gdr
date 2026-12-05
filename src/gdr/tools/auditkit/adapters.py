from __future__ import annotations

import math
import re
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

_PREFIX_RE = re.compile('^([A-Za-z]{1,6}[-_:])')
_COLLAPSE_RE = re.compile('([9Aa ])\\1+')
_ASCII_MASK_TABLE = str.maketrans({
    chr(i): '9' if chr(i).isdigit() else 'A' if chr(i).isupper() else 'a' if chr(i).islower() else ' ' if chr(i).isspace() else chr(i)
    for i in range(128)
})


def _len_bucket(n: int) -> str:
    if n <= 256:
        return '<=256'
    if n <= 1024:
        return '<=1k'
    if n <= 10240:
        return '<=10k'
    return '>10k'


class JsonStructureAdapter:
    def __init__(
        self,
        *,
        max_mask_chars: int = 64,
        max_list_items: int = 50,
        max_dict_keys: int = 50,
        collapse_maps_above: int | None = None,
        track_field_metrics: bool = True,
        max_metric_fields: int = 30,
    ) -> None:
        self.max_mask_chars = max_mask_chars
        self.max_list_items = max_list_items
        self.max_dict_keys = max_dict_keys
        self.collapse_maps_above = collapse_maps_above
        self.track_field_metrics = track_field_metrics
        self.max_metric_fields = max_metric_fields

    def fingerprint_coarse(self, raw: Any) -> str:
        return self._mask(raw, collapse=True, keep_prefix=False)

    def fingerprint_detail(self, raw: Any) -> str:
        return self._mask(raw, collapse=False, keep_prefix=True)

    def _mask_string(self, val: str, *, collapse: bool, keep_prefix: bool) -> str:
        if not val:
            return 'STR(EMPTY)'
        if not val.strip():
            return 'STR(WHITESPACE)'
        if len(val) > self.max_mask_chars:
            head = val[:512]
            flags: list[str] = [f'len{_len_bucket(len(val))}' if collapse else f'len={len(val)}']
            if '\n' in val:
                flags.append('nl')
            if '<' in head and '>' in head:
                flags.append('markup')
            if not collapse:
                preview = self._mask_short(val[:24], collapse=True, keep_prefix=keep_prefix)
                flags.append(f'head={preview}')
            return f"TEXT({','.join(flags)})"
        return self._mask_short(val, collapse=collapse, keep_prefix=keep_prefix)

    def _mask_short(self, val: str, *, collapse: bool, keep_prefix: bool) -> str:
        prefix = ''
        rest = val
        if keep_prefix:
            m = _PREFIX_RE.match(val)
            if m:
                prefix = f'[{m.group(1)}]'
                rest = val[len(m.group(1)):]
        if rest.isascii():
            s = rest.translate(_ASCII_MASK_TABLE)
        else:
            s = ''.join(
                '9' if c.isdigit() else 'A' if c.isupper() else 'a' if c.islower() else ' ' if c.isspace() else c
                for c in rest
            )
        if collapse:
            s = _COLLAPSE_RE.sub('\\1+', s)
        return f'{prefix}{s}'

    def _mask(self, val: Any, *, collapse: bool, keep_prefix: bool) -> str:
        if val is None:
            return 'NULL'
        if isinstance(val, bool):
            return 'BOOL'
        if isinstance(val, int):
            sign = '-' if val < 0 else ''
            return f'INT({sign})' if collapse else f'INT({sign}{len(str(abs(val)))})'
        if isinstance(val, float):
            if not math.isfinite(val):
                return f'FLOAT({val})'
            return f"FLOAT({('-' if val < 0 else '')}num)"
        if isinstance(val, str):
            return self._mask_string(val, collapse=collapse, keep_prefix=keep_prefix)
        if isinstance(val, (date, datetime)):
            return f'TEMPORAL({type(val).__name__})'
        if isinstance(val, (list, tuple)):
            sample = val[:self.max_list_items]
            inner = sorted({self._mask(v, collapse=collapse, keep_prefix=keep_prefix) for v in sample})
            suffix = ', ...' if len(val) > self.max_list_items else ''
            return f"LIST[{', '.join(inner)}{suffix}]"
        if isinstance(val, dict):
            if self.collapse_maps_above is not None and len(val) > self.collapse_maps_above:
                sample_vals = list(val.values())[:self.max_list_items]
                val_shapes = sorted({self._mask(v, collapse=collapse, keep_prefix=keep_prefix) for v in sample_vals})
                len_tag = _len_bucket(len(val)) if collapse else f'={len(val)}'
                shapes_str = ', '.join(val_shapes)
                return f'MAP(n{len_tag}){{{shapes_str}}}'            
            sorted_items = sorted(val.items(), key=lambda kv: str(kv[0]))
            shown = sorted_items[:self.max_dict_keys]
            fields = ', '.join(
                f'{k}:{self._mask(v, collapse=collapse, keep_prefix=keep_prefix)}' for k, v in shown
            )
            if len(sorted_items) > self.max_dict_keys:
                fields = f'{fields}, ...(+{len(sorted_items) - self.max_dict_keys})'
            return f'DICT{{{fields}}}'
        return f'TYPE({type(val).__name__})'

    def extract_metrics(self, raw: Any, parsed: Any | None) -> dict[str, float | int]:
        metrics: dict[str, float | int] = {}
        if isinstance(raw, str):
            metrics['str_len'] = len(raw)
        elif isinstance(raw, dict):
            metrics['key_count'] = len(raw)
            if self.track_field_metrics:
                empty_count = 0
                tracked = 0
                items = (
                    sorted(raw.items(), key=lambda kv: str(kv[0]))
                    if len(raw) > self.max_metric_fields
                    else raw.items()
                )
                for k, v in items:
                    if v is None or (isinstance(v, str) and not v.strip()):
                        empty_count += 1
                    if tracked < self.max_metric_fields and isinstance(v, str):
                        metrics[f'field.{k}.len'] = len(v)
                        metrics[f'field.{k}.empty'] = 1 if not v.strip() else 0
                        tracked += 1
                metrics['raw.empty_fields'] = empty_count
        if isinstance(parsed, dict):
            for k, v in parsed.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                    metrics[f'parsed.{k}'] = float(v)
        return metrics

    def serialize(self, raw: Any) -> Any:
        if raw is None or isinstance(raw, (str, int, float, bool)):
            return raw
        if isinstance(raw, (Path, date, datetime)):
            return raw.isoformat() if isinstance(raw, (date, datetime)) else str(raw)
        if is_dataclass(raw) and not isinstance(raw, type):
            return self.serialize(asdict(raw))
        if isinstance(raw, dict):
            return {str(k): self.serialize(v) for k, v in raw.items()}
        if isinstance(raw, (list, tuple)):
            return [self.serialize(v) for v in raw]
        if isinstance(raw, set):
            return sorted((self.serialize(v) for v in raw), key=str)
        return str(raw)