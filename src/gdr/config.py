from __future__ import annotations
import dataclasses
import enum
import json
import tomllib
from pathlib import Path
from typing import Any, Mapping, TypeVar

T = TypeVar('T')


class ConfigError(ValueError):
    pass


class UnsupportedConfigFormatError(ConfigError):
    pass


class UnknownConfigKeysError(ConfigError):
    pass


def is_dataclass_type(tp: Any) -> bool:
    return isinstance(tp, type) and dataclasses.is_dataclass(tp)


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

    # Unwrap GDR RunManifest JSON files seamlessly
    if 'run_id' in data and isinstance(data.get('resolved_kwargs'), dict):
        data = dict(data['resolved_kwargs'])

    if section is not None:
        if section not in data:
            raise ConfigError(f"Section {section!r} not found in config '{cfg_path}'.")
        sub = data[section]
        if not isinstance(sub, dict):
            raise ConfigError(f"Section {section!r} in '{cfg_path}' must be a mapping/object.")
        return dict(sub)

    return dict(data)


def validate_config_keys(
    config: Mapping[str, Any],
    valid_keys: set[str],
    *,
    source: str = 'config',
) -> None:
    unknown = sorted(set(config.keys()) - valid_keys)
    if unknown:
        raise UnknownConfigKeysError(
            f"Unknown key(s) in {source}: {unknown}. Valid keys: {sorted(valid_keys)}"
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
    kwargs: dict[str, Any] = {}
    for (name, val) in values.items():
        f = fields_by_name[name]
        if is_dataclass_type(f.type) and isinstance(val, Mapping):
            kwargs[name] = coerce_dataclass(f.type, val)
        elif isinstance(f.type, type) and issubclass(f.type, enum.Enum) and isinstance(val, str):
            kwargs[name] = f.type[val] if val in f.type.__members__ else val
        elif f.type is Path and isinstance(val, str):
            kwargs[name] = Path(val)
        else:
            kwargs[name] = val
    return cls(**kwargs)