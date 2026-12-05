from __future__ import annotations

import dataclasses
import enum
import json
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
import types
import typing
from pathlib import Path
from typing import Any, Mapping, TypeVar

T = TypeVar('T')


class ConfigError(ValueError):
    pass


class UnsupportedConfigFormatError(ConfigError):
    pass


class UnknownConfigKeysError(ConfigError):
    pass


class InvalidConfigValueError(ConfigError):
    pass


def is_dataclass_type(tp: Any) -> bool:
    return isinstance(tp, type) and dataclasses.is_dataclass(tp)


def _unwrap_annotation(annotation: Any) -> Any:
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is typing.Annotated and args:
        return _unwrap_annotation(args[0])
    union_types = (typing.Union, getattr(types, 'UnionType', ()))
    if origin in union_types:
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _unwrap_annotation(non_none[0])
    return annotation


def _coerce_value(annotation: Any, val: Any, *, field_path: str) -> Any:
    ann = _unwrap_annotation(annotation)
    if val is None:
        return None
    if is_dataclass_type(ann):
        if not isinstance(val, Mapping):
            raise InvalidConfigValueError(
                f'Expected mapping for dataclass field {field_path!r}, got {type(val).__name__}.'
            )
        return coerce_dataclass(ann, val)
    if isinstance(ann, type) and issubclass(ann, enum.Enum):
        if isinstance(val, ann):
            return val
        if isinstance(val, str):
            if val in ann.__members__:
                return ann[val]
            prefix = f'{ann.__name__}.'
            if val.startswith(prefix) and val[len(prefix):] in ann.__members__:
                return ann[val[len(prefix):]]
        valid = ', '.join(ann.__members__.keys())
        raise InvalidConfigValueError(
            f'Invalid {ann.__name__} value {val!r} for {field_path!r}; expected one of [{valid}].'
        )
    if ann is Path:
        if isinstance(val, Path):
            return val
        if isinstance(val, str):
            return Path(val)
        raise InvalidConfigValueError(
            f'Expected path string for {field_path!r}, got {type(val).__name__}.'
        )
    origin = typing.get_origin(ann)
    args = typing.get_args(ann)
    if origin in (list, tuple, set) and isinstance(val, (list, tuple, set)):
        elem_ann = args[0] if args else Any
        coerced_items = [
            _coerce_value(elem_ann, item, field_path=f'{field_path}[{idx}]')
            for idx, item in enumerate(val)
        ]
        return origin(coerced_items)
    return val


def load_config_file(path: Path | str, *, section: str | None = None) -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f'Config file not found: {cfg_path}')
    suffix = cfg_path.suffix.lower()
    raw_text = cfg_path.read_text(encoding='utf-8')
    if suffix == '.json':
        data = json.loads(raw_text)
    elif suffix == '.toml':
        data = tomllib.loads(raw_text)
    elif suffix in ('.yaml', '.yml'):
        try:
            import yaml
        except ImportError as exc:
            raise ImportError(
                f"Cannot load YAML config '{cfg_path}' without PyYAML. Install with: pip install pyyaml"
            ) from exc
        data = yaml.safe_load(raw_text)
        if data is None:
            data = {}
    else:
        raise UnsupportedConfigFormatError(
            f"Unsupported config extension {suffix!r} for '{cfg_path}'; expected .toml, .json, .yaml, or .yml."
        )
    if not isinstance(data, dict):
        raise ConfigError(f"Config file '{cfg_path}' must contain a mapping/object at top level.")

    is_manifest = 'run_id' in data and isinstance(data.get('resolved_kwargs'), dict)
    if section is not None:
        if section in data:
            sub = data[section]
        elif is_manifest and section in data['resolved_kwargs']:
            sub = data['resolved_kwargs'][section]
        else:
            raise ConfigError(f"Section {section!r} not found in config '{cfg_path}'.")
        if not isinstance(sub, dict):
            raise ConfigError(f"Section {section!r} in '{cfg_path}' must be a mapping/object.")
        return dict(sub)

    if is_manifest:
        return dict(data['resolved_kwargs'])
    return dict(data)


def validate_config_keys(config: Mapping[str, Any], valid_keys: set[str], *, source: str = 'config') -> None:
    unknown = sorted(set(config.keys()) - valid_keys)
    if unknown:
        raise UnknownConfigKeysError(
            f'Unknown key(s) in {source}: {unknown}. Valid keys: {sorted(valid_keys)}'
        )


def dataclass_field_default(field_obj: dataclasses.Field[Any]) -> tuple[bool, Any]:
    if field_obj.default is not dataclasses.MISSING:
        return (True, field_obj.default)
    if field_obj.default_factory is not dataclasses.MISSING:
        return (True, field_obj.default_factory())
    return (False, None)


def coerce_dataclass(cls: type[T], values: Mapping[str, Any]) -> T:
    if not is_dataclass_type(cls):
        raise TypeError(f'{cls!r} is not a dataclass type.')
    fields_by_name = {f.name: f for f in dataclasses.fields(cls)}
    validate_config_keys(values, set(fields_by_name), source=cls.__name__)
    try:
        hints = typing.get_type_hints(cls, include_extras=True)
    except Exception as exc:
        raise ConfigError(
            f'Failed to resolve type hints for dataclass {cls.__name__}: {exc}'
        ) from exc
    kwargs: dict[str, Any] = {}
    for name, val in values.items():
        ann = hints.get(name, fields_by_name[name].type)
        kwargs[name] = _coerce_value(ann, val, field_path=f'{cls.__name__}.{name}')
    return cls(**kwargs)