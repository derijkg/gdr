from __future__ import annotations

import argparse
import dataclasses
import enum
import functools
import inspect
import json
import re
import shlex
import shutil
import sys
import time
import types
import typing
from collections.abc import Sequence as AbcSequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from .config import (
    ConfigError,
    UnknownConfigKeysError,
    dataclass_field_default,
    is_dataclass_type,
    load_config_file,
)
from .repro import git_metadata as _git_metadata


class InvalidEnumChoiceError(ValueError):
    pass


class UnresolvedAnnotationError(TypeError):
    pass


def json_default(obj: Any) -> Any:
    if isinstance(obj, enum.Enum):
        return obj.name
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    return str(obj)


def _parse_enum(cls: type[enum.Enum], val: Any) -> enum.Enum:
    if isinstance(val, cls):
        return val
    if isinstance(val, str):
        if val in cls.__members__:
            return cls[val]
        prefix = f'{cls.__name__}.'
        if val.startswith(prefix):
            member_name = val[len(prefix):]
            if member_name in cls.__members__:
                return cls[member_name]
    valid = ', '.join(cls.__members__.keys())
    raise InvalidEnumChoiceError(f'Invalid {cls.__name__} value {val!r}; expected one of [{valid}]')


@dataclass
class RunContext:
    target_name: str
    argv: list[str]
    resolved_kwargs: dict[str, Any]
    command_str: str
    started_at: str
    exec_argv: list[str] = field(default_factory=list)
    git_commit: str | None = None
    git_dirty: bool | None = None
    duration_s: float | None = None
    status: str = 'running'
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class CliHook(Protocol):
    def on_start(self, ctx: RunContext) -> None:
        ...

    def on_success(self, ctx: RunContext, result: Any) -> None:
        ...

    def on_error(self, ctx: RunContext, exc: Exception) -> None:
        ...


@dataclass
class _TypeSpec:
    converter: Callable[[str], Any]
    is_list: bool = False
    is_bool: bool = False
    choices: tuple[Any, ...] | None = None
    collection_type: type | None = None
    post_converter: Callable[[Any], Any] | None = None
    annotated_help: str | None = None


@dataclass
class _DataclassPlan:
    param_name: str
    cls: type[Any]
    leaf_paths: dict[str, tuple[str, ...]]
    sub_plans: dict[tuple[str, ...], type[Any]]


def _str_to_bool(val: str) -> bool:
    v = val.strip().lower()
    if v in ('1', 'true', 't', 'yes', 'y'):
        return True
    if v in ('0', 'false', 'f', 'no', 'n'):
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: '{val}'")


def _json_dict(val: str) -> dict[str, Any]:
    try:
        parsed = json.loads(val)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f'Invalid JSON dict: {exc}') from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError(f'Expected JSON object (dict), got {type(parsed).__name__}')
    return parsed


def _format_type(annotation: Any) -> str:
    if annotation is inspect.Parameter.empty:
        return 'str'
    if isinstance(annotation, type):
        return annotation.__name__
    return str(annotation).replace('typing.', '')


def _unwrap_annotated(annotation: Any) -> tuple[Any, str | None]:
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is typing.Annotated and args:
        inner, inner_help = _unwrap_annotated(args[0])
        meta_str = next((m for m in args[1:] if isinstance(m, str)), None)
        return (inner, meta_str or inner_help)
    return (annotation, None)


def _get_type_hints_safe(obj: Any) -> tuple[dict[str, Any], Exception | None]:
    target = obj.func if isinstance(obj, functools.partial) else obj
    try:
        return (typing.get_type_hints(target, include_extras=True), None)
    except Exception as exc:
        return ({}, exc)


def _ensure_resolved_annotation(annotation: Any, *, owner: str, hint_exc: Exception | None) -> Any:
    if isinstance(annotation, str):
        cause = f' ({type(hint_exc).__name__}: {hint_exc})' if hint_exc is not None else ''
        raise UnresolvedAnnotationError(
            f'Unresolved string annotation {annotation!r} on {owner}{cause}. '
            'Define referenced types at module scope when using `from __future__ import annotations`.'
        )
    return annotation


def _resolve_type(annotation: Any) -> _TypeSpec:
    if annotation is inspect.Parameter.empty:
        return _TypeSpec(converter=str)
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is typing.Annotated and args:
        spec = _resolve_type(args[0])
        meta_str = next((m for m in args[1:] if isinstance(m, str)), None)
        if meta_str and not spec.annotated_help:
            spec.annotated_help = meta_str
        return spec
    if origin is typing.Literal:
        base_type = type(args[0]) if args else str
        return _TypeSpec(converter=base_type, choices=args)
    union_types = (typing.Union, getattr(types, 'UnionType', ()))
    if origin in union_types:
        non_none = [a for a in args if a is not type(None)]
        if non_none:
            return _resolve_type(non_none[0])
        return _TypeSpec(converter=str)
    if origin in (list, tuple, set, Sequence, AbcSequence):
        if origin is tuple and args and not (len(args) == 2 and args[1] is Ellipsis):
            if len(set(args)) > 1:
                raise TypeError(
                    f'Heterogeneous tuple annotation {annotation!r} is not supported; use tuple[T, ...] or list[T].'
                )
            elem_type = args[0]
        else:
            elem_type = args[0] if args else str
        elem_spec = _resolve_type(elem_type)
        coll_type = origin if origin in (list, tuple, set) else list
        return _TypeSpec(
            converter=elem_spec.converter,
            is_list=True,
            choices=elem_spec.choices,
            collection_type=coll_type,
            post_converter=elem_spec.post_converter,
        )
    if annotation is dict or origin is dict:
        return _TypeSpec(converter=_json_dict)
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        names = tuple(e.name for e in annotation)
        return _TypeSpec(
            converter=str,
            choices=names,
            post_converter=lambda v, cls=annotation: _parse_enum(cls, v),
        )
    if annotation is Path:
        return _TypeSpec(
            converter=Path,
            post_converter=lambda v: Path(v) if isinstance(v, str) else v,
        )
    if annotation is bool:
        return _TypeSpec(converter=_str_to_bool, is_bool=True)
    if annotation in (int, float, str):
        return _TypeSpec(converter=annotation)
    return _TypeSpec(converter=str)


def _safe_doc(target: Callable[..., Any], first_line_only: bool = False) -> str | None:
    doc = inspect.getdoc(target)
    if not doc:
        return None
    if first_line_only:
        doc = doc.splitlines()[0].strip()
    return doc.replace('%', '%%')


def _extract_param_docs(target: Callable[..., Any]) -> dict[str, str]:
    doc = inspect.getdoc(target)
    if not doc:
        return {}
    param_docs: dict[str, str] = {}
    in_args = False
    current_param: str | None = None
    arg_pattern = re.compile('^\\s{2,}(\\w+)(?:\\s*\\([^)]*\\))?\\s*:\\s*(.*)$')
    for line in doc.splitlines():
        stripped = line.strip()
        if re.match('^(Args|Arguments|Parameters)\\s*:\\s*$', stripped, re.IGNORECASE):
            in_args = True
            current_param = None
            continue
        if in_args:
            if stripped and not line.startswith((' ', '\t')):
                break
            match = arg_pattern.match(line)
            if match:
                current_param = match.group(1)
                param_docs[current_param] = match.group(2).strip()
            elif current_param and stripped:
                param_docs[current_param] = f'{param_docs[current_param]} {stripped}'.strip()
    return param_docs


def _is_injected_type(annotation: Any, injected: Mapping[type, Callable[[], Any]]) -> type | None:
    inner, _ = _unwrap_annotated(annotation)
    if isinstance(inner, type) and inner in injected:
        return inner
    return None


def _add_leaf_argument(
    parser: argparse.ArgumentParser,
    *,
    cli_name: str,
    dest: str,
    annotation: Any,
    has_default: bool,
    default_val: Any,
    desc: str,
    positional: bool = False,
    positional_name: str = '',
    debug: bool = False,
) -> _TypeSpec:
    spec = _resolve_type(annotation)
    desc = (spec.annotated_help or desc).replace('%', '%%')
    if debug:
        print(f"[debug-cli] Param '{dest}': annotation={annotation}, default={default_val!r}, is_list={spec.is_list}")
    if spec.is_bool or (has_default and isinstance(default_val, bool)):
        bool_kwargs: dict[str, Any] = {
            'dest': dest,
            'action': argparse.BooleanOptionalAction,
            'help': desc,
        }
        if has_default:
            bool_kwargs['default'] = default_val
        else:
            bool_kwargs['required'] = True
            bool_kwargs['default'] = argparse.SUPPRESS
        parser.add_argument(f'--{cli_name}', **bool_kwargs)
        return spec
    kwargs: dict[str, Any] = {'type': spec.converter, 'default': default_val, 'help': desc}
    if spec.choices:
        kwargs['choices'] = spec.choices
    if spec.is_list:
        kwargs['nargs'] = '*' if has_default else '+'
    if positional:
        if not spec.is_list and has_default:
            kwargs['nargs'] = '?'
        parser.add_argument(positional_name, **kwargs)
    else:
        kwargs['dest'] = dest
        kwargs['required'] = not has_default
        parser.add_argument(f'--{cli_name}', **kwargs)
    return spec


def _bind_dataclass_fields(
    dc_cls: type[Any],
    parser: argparse.ArgumentParser,
    *,
    param_name: str,
    dest_prefix: str,
    cli_prefix: str,
    path_prefix: tuple[str, ...],
    default_instance: Any,
    has_default_instance: bool,
    config_mapping: Mapping[str, Any],
    specs: dict[str, _TypeSpec],
    plan: _DataclassPlan,
    debug: bool,
) -> None:
    hints, hint_exc = _get_type_hints_safe(dc_cls)
    for f in dataclasses.fields(dc_cls):
        if not f.init:
            continue
        f_ann = _ensure_resolved_annotation(
            hints.get(f.name, f.type),
            owner=f'{dc_cls.__name__}.{f.name}',
            hint_exc=hint_exc,
        )
        inner_ann, _ = _unwrap_annotated(f_ann)
        cur_path = (*path_prefix, f.name)
        f_cli = f"{cli_prefix}.{f.name.replace('_', '-')}"
        f_dest = f'{dest_prefix}.{f.name}'
        if has_default_instance and default_instance is not None:
            has_f_def = True
            f_def_val = getattr(default_instance, f.name)
        else:
            has_f_def, f_def_val = dataclass_field_default(f)
        cfg_val = config_mapping.get(f.name) if isinstance(config_mapping, Mapping) else None
        if is_dataclass_type(inner_ann):
            plan.sub_plans[cur_path] = inner_ann
            if cfg_val is not None and not isinstance(cfg_val, Mapping):
                raise ConfigError(
                    f'Invalid config value for {dest_prefix}.{f.name}: expected mapping/object, got {type(cfg_val).__name__}.'
                )
            nested_cfg = cfg_val if isinstance(cfg_val, Mapping) else {}
            _bind_dataclass_fields(
                inner_ann,
                parser,
                param_name=param_name,
                dest_prefix=f_dest,
                cli_prefix=f_cli,
                path_prefix=cur_path,
                default_instance=f_def_val,
                has_default_instance=has_f_def,
                config_mapping=nested_cfg,
                specs=specs,
                plan=plan,
                debug=debug,
            )
            continue
        has_override = isinstance(config_mapping, Mapping) and f.name in config_mapping
        final_has_def = has_f_def or has_override
        final_def = cfg_val if has_override else f_def_val if has_f_def else None
        desc = f'{f.name} (type: {_format_type(f_ann)})'
        specs[f_dest] = _add_leaf_argument(
            parser,
            cli_name=f_cli,
            dest=f_dest,
            annotation=f_ann,
            has_default=final_has_def,
            default_val=final_def,
            desc=desc,
            debug=debug,
        )
        plan.leaf_paths[f_dest] = cur_path


def _collect_valid_dc_tree(dc_cls: type[Any]) -> dict[str, Any]:
    hints, hint_exc = _get_type_hints_safe(dc_cls)
    tree: dict[str, Any] = {}
    for f in dataclasses.fields(dc_cls):
        if not f.init:
            continue
        f_ann = _ensure_resolved_annotation(
            hints.get(f.name, f.type),
            owner=f'{dc_cls.__name__}.{f.name}',
            hint_exc=hint_exc,
        )
        inner_ann, _ = _unwrap_annotated(f_ann)
        if is_dataclass_type(inner_ann):
            tree[f.name] = _collect_valid_dc_tree(inner_ann)
        else:
            tree[f.name] = None
    return tree


def _validate_config_against_schema(
    config_defaults: Mapping[str, Any],
    valid_schema: Mapping[str, Any],
    *,
    source: str,
) -> None:
    if not config_defaults:
        return
    unknown = sorted(set(config_defaults.keys()) - set(valid_schema.keys()))
    if unknown:
        raise UnknownConfigKeysError(
            f'Unknown config key(s) in {source}: {unknown}. Valid keys: {sorted(valid_schema.keys())}'
        )
    for k, v in config_defaults.items():
        sub_schema = valid_schema[k]
        if isinstance(sub_schema, dict):
            if not isinstance(v, Mapping):
                raise ConfigError(
                    f'Invalid config value for {source}.{k}: expected mapping/object, got {type(v).__name__}.'
                )
            _validate_config_against_schema(v, sub_schema, source=f'{source}.{k}')


def _resolve_config_for_target(
    raw_config: Mapping[str, Any],
    dc_param_names: list[str],
    valid_schema: Mapping[str, Any],
) -> dict[str, Any]:
    if not raw_config:
        return {}
    if len(dc_param_names) == 1:
        dc_name = dc_param_names[0]
        if dc_name not in raw_config:
            dc_schema = valid_schema.get(dc_name)
            if isinstance(dc_schema, dict) and any(k in dc_schema for k in raw_config):
                return {dc_name: dict(raw_config)}
    return dict(raw_config)


def _bind_signature_to_parser(
    target: Callable[..., Any],
    parser: argparse.ArgumentParser,
    *,
    skip_first_param: bool = False,
    dest_prefix: str = '',
    config_defaults: dict[str, Any] | None = None,
    injected: Mapping[type, Callable[[], Any]] | None = None,
    debug: bool = False,
) -> tuple[dict[str, _TypeSpec], dict[str, _DataclassPlan], dict[str, type], dict[str, Any], list[str]]:
    sig = inspect.signature(target)
    type_hints, hint_exc = _get_type_hints_safe(target)
    param_docs = _extract_param_docs(target)
    specs: dict[str, _TypeSpec] = {}
    dc_plans: dict[str, _DataclassPlan] = {}
    injected_params: dict[str, type] = {}
    valid_schema: dict[str, Any] = {}
    dc_param_names: list[str] = []
    raw_cfg = config_defaults or {}
    injected_map = injected or {}
    target_label = getattr(target, '__qualname__', getattr(target, '__name__', 'callable'))
    params = list(sig.parameters.items())
    if skip_first_param and params:
        params = params[1:]
    resolved_annotations: dict[str, Any] = {}
    for name, param in params:
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        annotation = _ensure_resolved_annotation(
            type_hints.get(name, param.annotation),
            owner=f'{target_label}({name})',
            hint_exc=hint_exc,
        )
        resolved_annotations[name] = annotation
        inj_type = _is_injected_type(annotation, injected_map)
        if inj_type is not None:
            injected_params[name] = inj_type
            continue
        inner_ann, _ = _unwrap_annotated(annotation)
        if is_dataclass_type(inner_ann):
            dc_param_names.append(name)
            valid_schema[name] = _collect_valid_dc_tree(inner_ann)
        else:
            valid_schema[name] = None
    resolved_cfg = _resolve_config_for_target(raw_cfg, dc_param_names, valid_schema)
    for name, param in params:
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if name in injected_params:
            continue
        annotation = resolved_annotations[name]
        inner_ann, _ = _unwrap_annotated(annotation)
        dest = f'{dest_prefix}{name}'
        cli_name = name.replace('_', '-')
        if is_dataclass_type(inner_ann):
            plan = _DataclassPlan(param_name=name, cls=inner_ann, leaf_paths={}, sub_plans={})
            has_dc_def = param.default is not inspect.Parameter.empty
            dc_def_inst = param.default if has_dc_def else None
            cfg_entry = resolved_cfg.get(name)
            if cfg_entry is not None and not isinstance(cfg_entry, Mapping):
                raise ConfigError(
                    f'Invalid config value for {name}: expected mapping/object, got {type(cfg_entry).__name__}.'
                )
            nested_cfg = cfg_entry if isinstance(cfg_entry, Mapping) else {}
            _bind_dataclass_fields(
                inner_ann,
                parser,
                param_name=name,
                dest_prefix=dest,
                cli_prefix=cli_name,
                path_prefix=(),
                default_instance=dc_def_inst,
                has_default_instance=has_dc_def,
                config_mapping=nested_cfg,
                specs=specs,
                plan=plan,
                debug=debug,
            )
            dc_plans[dest] = plan
            continue
        has_config_override = name in resolved_cfg
        has_default = param.default is not inspect.Parameter.empty or has_config_override
        default_val = (
            resolved_cfg[name]
            if has_config_override
            else param.default
            if param.default is not inspect.Parameter.empty
            else None
        )
        desc = param_docs.get(name) or f'{name} (type: {_format_type(annotation)})'
        specs[dest] = _add_leaf_argument(
            parser,
            cli_name=cli_name,
            dest=dest,
            annotation=annotation,
            has_default=has_default,
            default_val=default_val,
            desc=desc,
            positional=param.kind == inspect.Parameter.POSITIONAL_ONLY,
            positional_name=name,
            debug=debug,
        )
    return (specs, dc_plans, injected_params, valid_schema, dc_param_names)


def _apply_post_conversions(kwargs: dict[str, Any], specs: dict[str, _TypeSpec]) -> dict[str, Any]:
    converted: dict[str, Any] = {}
    for key, val in kwargs.items():
        spec = specs.get(key)
        if spec is None or val is None:
            converted[key] = val
            continue
        if spec.is_list and isinstance(val, (list, tuple, set)):
            items = [spec.post_converter(x) if spec.post_converter else x for x in val]
            coll = spec.collection_type or list
            converted[key] = coll(items)
        elif spec.post_converter is not None:
            converted[key] = spec.post_converter(val)
        else:
            converted[key] = val
    return converted


def _reconstruct_dataclasses(
    kwargs: dict[str, Any],
    dc_plans: dict[str, _DataclassPlan],
    *,
    prefix_strip: str = '',
) -> dict[str, Any]:
    result = dict(kwargs)
    for plan_dest, plan in dc_plans.items():
        nested: dict[str, Any] = {}
        for leaf_dest, path in plan.leaf_paths.items():
            key = leaf_dest[len(prefix_strip):] if prefix_strip and leaf_dest.startswith(prefix_strip) else leaf_dest
            val = result.pop(key)
            cur = nested
            for part in path[:-1]:
                cur = cur.setdefault(part, {})
            cur[path[-1]] = val

        def _build(cls: type[Any], data: dict[str, Any], cur_prefix: tuple[str, ...]) -> Any:
            built: dict[str, Any] = {}
            for k, v in data.items():
                sub_path = (*cur_prefix, k)
                if sub_path in plan.sub_plans and isinstance(v, dict):
                    built[k] = _build(plan.sub_plans[sub_path], v, sub_path)
                else:
                    built[k] = v
            return cls(**built)

        out_key = (
            plan_dest[len(prefix_strip):]
            if prefix_strip and plan_dest.startswith(prefix_strip)
            else plan_dest
        )
        result[out_key] = _build(plan.cls, nested, ())
    return result


def _is_single_callable(target: Any) -> bool:
    return inspect.isfunction(target) or inspect.ismethod(target) or isinstance(target, functools.partial)


def _extract_class_entries(cls: type) -> list[tuple[str, Callable[..., Any], str]]:
    entries: list[tuple[str, Callable[..., Any], str]] = []
    for name in dir(cls):
        if name.startswith('_'):
            continue
        try:
            static_attr = inspect.getattr_static(cls, name)
        except AttributeError:
            continue
        if isinstance(static_attr, staticmethod):
            entries.append((name, getattr(cls, name), 'static'))
        elif isinstance(static_attr, classmethod):
            entries.append((name, getattr(cls, name), 'classmethod'))
        elif inspect.isfunction(static_attr):
            entries.append((name, static_attr, 'instance'))
    return entries


def _extract_instance_entries(obj: Any) -> list[tuple[str, Callable[..., Any]]]:
    entries: list[tuple[str, Callable[..., Any]]] = []
    cls = type(obj)
    for name in dir(obj):
        if name.startswith('_'):
            continue
        try:
            static_attr = inspect.getattr_static(cls, name)
        except AttributeError:
            continue
        if isinstance(static_attr, (staticmethod, classmethod)) or inspect.isfunction(static_attr):
            attr = getattr(obj, name)
            if callable(attr):
                entries.append((name, attr))
    return entries


def _preparse_meta_flags(raw_args: list[str]) -> tuple[bool, bool, dict[str, Any], str | None, list[str]]:
    meta = argparse.ArgumentParser(add_help=False)
    meta.add_argument('--debug-cli', action='store_true')
    meta.add_argument('--dry-run-cli', action='store_true')
    meta.add_argument('--from-config-cli', type=Path, default=None)
    known, remaining = meta.parse_known_args(raw_args)
    config_defaults: dict[str, Any] = {}
    config_source: str | None = None
    if known.from_config_cli is not None:
        config_source = str(known.from_config_cli)
        config_defaults = load_config_file(known.from_config_cli)
    return (known.debug_cli, known.dry_run_cli, config_defaults, config_source, remaining)


def _build_exec_argv(prog: str | None, raw_args: list[str]) -> list[str]:
    argv0 = sys.argv[0] if sys.argv else ''
    if argv0:
        argv0_path = Path(argv0)
        if argv0_path.exists():
            resolved = str(argv0_path.resolve())
            if argv0_path.suffix.lower() == '.py':
                return [sys.executable, resolved, *raw_args]
            return [resolved, *raw_args]
    if prog:
        found = shutil.which(prog)
        return [found or prog, *raw_args]
    return [sys.executable, argv0 or 'cli', *raw_args]

def _split_call_args(
    fn: Callable[..., Any],
    kwargs: dict[str, Any],
    *,
    skip_first: bool = False,
) -> tuple[list[Any], dict[str, Any]]:
    sig = inspect.signature(fn)
    pos_args: list[Any] = []
    rem_kwargs = dict(kwargs)
    params = list(sig.parameters.values())
    if skip_first and params:
        params = params[1:]
    for param in params:
        if param.kind == inspect.Parameter.POSITIONAL_ONLY and param.name in rem_kwargs:
            pos_args.append(rem_kwargs.pop(param.name))
    return (pos_args, rem_kwargs)

def auto_cli(
    targets: Callable[..., Any] | Sequence[Callable[..., Any]] | type | Any,
    prog: str | None = None,
    argv: Sequence[str] | None = None,
    debug: bool = False,
    hooks: Sequence[CliHook] = (),
    injected: Mapping[type, Callable[[], Any]] | None = None,
) -> Any:
    raw_args = list(argv if argv is not None else sys.argv[1:])
    debug_flag, dry_run, config_defaults, config_source, parse_args_list = _preparse_meta_flags(raw_args)
    debug_mode = debug or debug_flag
    injected_map = dict(injected or {})

    parser = argparse.ArgumentParser(prog=prog, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        '--debug-cli',
        dest='__cli_debug__',
        action='store_true',
        help='Print diagnostic CLI metadata and full tracebacks',
    )
    parser.add_argument(
        '--dry-run-cli',
        dest='__cli_dry_run__',
        action='store_true',
        help='Print resolved parameters as JSON without executing',
    )
    parser.add_argument(
        '--from-config-cli',
        dest='__cli_from_config__',
        type=Path,
        default=None,
        help='Load parameter defaults from a TOML, JSON, YAML, or manifest.json file',
    )

    init_specs: dict[str, _TypeSpec] = {}
    init_dc_plans: dict[str, _DataclassPlan] = {}
    init_injected: dict[str, type] = {}
    init_schema: dict[str, Any] = {}
    init_dc_names: list[str] = []
    init_prefix = '__cli_init__'

    def _add_subcommand(
        subparsers: Any,
        name: str,
        fn: Callable[..., Any],
        *,
        skip_first: bool = False,
        kind: str = 'direct',
        owner_cls: type | None = None,
    ) -> None:
        sub = subparsers.add_parser(
            name.replace('_', '-'),
            description=_safe_doc(fn, first_line_only=False),
            help=_safe_doc(fn, first_line_only=True),
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        sub_specs, sub_dc_plans, sub_inj, sub_schema, sub_dc_names = _bind_signature_to_parser(
            fn,
            sub,
            skip_first_param=skip_first,
            config_defaults=config_defaults,
            injected=injected_map,
            debug=debug_mode,
        )
        sub.set_defaults(
            __cli_func__=fn,
            __cli_target_name__=name,
            __cli_specs__=sub_specs,
            __cli_dc_plans__=sub_dc_plans,
            __cli_injected__=sub_inj,
            __cli_schema__=sub_schema,
            __cli_dc_names__=sub_dc_names,
            __cli_kind__=kind,
            __cli_owner_cls__=owner_cls,
        )

    if _is_single_callable(targets):
        fn_doc = _safe_doc(targets, first_line_only=False)
        if fn_doc:
            parser.description = fn_doc
        specs, dc_plans, inj_params, schema, dc_names = _bind_signature_to_parser(
            targets,
            parser,
            config_defaults=config_defaults,
            injected=injected_map,
            debug=debug_mode,
        )
        target_name = getattr(targets, '__name__', getattr(getattr(targets, 'func', None), '__name__', 'command'))
        parser.set_defaults(
            __cli_func__=targets,
            __cli_target_name__=target_name,
            __cli_specs__=specs,
            __cli_dc_plans__=dc_plans,
            __cli_injected__=inj_params,
            __cli_schema__=schema,
            __cli_dc_names__=dc_names,
            __cli_kind__='direct',
            __cli_owner_cls__=None,
        )
    elif inspect.isclass(targets):
        entries = _extract_class_entries(targets)
        if not entries:
            raise ValueError(f"Class '{targets.__name__}' has no public methods to expose.")
        if targets.__init__ is not object.__init__:
            init_specs, init_dc_plans, init_injected, init_schema, init_dc_names = _bind_signature_to_parser(
                targets.__init__,
                parser,
                skip_first_param=True,
                dest_prefix=init_prefix,
                config_defaults=config_defaults,
                injected=injected_map,
                debug=debug_mode,
            )
        subparsers = parser.add_subparsers(dest='__cli_command__', required=True)
        for name, fn, kind in entries:
            _add_subcommand(
                subparsers,
                name,
                fn,
                skip_first=kind == 'instance',
                kind=kind,
                owner_cls=targets,
            )
    elif isinstance(targets, (list, tuple)):
        if not targets or not all(_is_single_callable(fn) for fn in targets):
            raise TypeError('Sequence passed to auto_cli must be a non-empty list/tuple of callables.')
        subparsers = parser.add_subparsers(dest='__cli_command__', required=True)
        for fn in targets:
            fn_name = getattr(fn, '__name__', getattr(getattr(fn, 'func', None), '__name__', 'command'))
            _add_subcommand(subparsers, fn_name, fn)
    elif not isinstance(targets, (str, bytes, int, float, bool, dict)):
        entries = _extract_instance_entries(targets)
        if entries:
            subparsers = parser.add_subparsers(dest='__cli_command__', required=True)
            for name, fn in entries:
                _add_subcommand(subparsers, name, fn)
        elif callable(targets):
            fn_doc = _safe_doc(targets, first_line_only=False)
            if fn_doc:
                parser.description = fn_doc
            specs, dc_plans, inj_params, schema, dc_names = _bind_signature_to_parser(
                targets,
                parser,
                config_defaults=config_defaults,
                injected=injected_map,
                debug=debug_mode,
            )
            parser.set_defaults(
                __cli_func__=targets,
                __cli_target_name__=type(targets).__name__,
                __cli_specs__=specs,
                __cli_dc_plans__=dc_plans,
                __cli_injected__=inj_params,
                __cli_schema__=schema,
                __cli_dc_names__=dc_names,
                __cli_kind__='direct',
                __cli_owner_cls__=None,
            )
        else:
            raise TypeError(f"Object of type '{type(targets).__name__}' has no public methods and is not callable.")
    else:
        raise TypeError(f'Unsupported target type for auto_cli: {type(targets).__name__}')

    parsed = parser.parse_args(parse_args_list)
    raw_ns = vars(parsed).copy()
    target_func: Callable[..., Any] = raw_ns.pop('__cli_func__')
    target_name: str = raw_ns.pop('__cli_target_name__')
    specs = raw_ns.pop('__cli_specs__')
    dc_plans: dict[str, _DataclassPlan] = raw_ns.pop('__cli_dc_plans__')
    injected_params: dict[str, type] = raw_ns.pop('__cli_injected__')
    method_schema: dict[str, Any] = raw_ns.pop('__cli_schema__')
    dc_names: list[str] = raw_ns.pop('__cli_dc_names__')
    call_kind: str = raw_ns.pop('__cli_kind__')
    owner_cls: type | None = raw_ns.pop('__cli_owner_cls__')
    raw_ns.pop('__cli_command__', None)
    raw_ns.pop('__cli_debug__', None)
    raw_ns.pop('__cli_dry_run__', None)
    raw_ns.pop('__cli_from_config__', None)

    if config_defaults and config_source is not None:
        combined_schema = {**init_schema, **method_schema}
        combined_dc_names = list(dict.fromkeys([*init_dc_names, *dc_names]))
        resolved_for_check = _resolve_config_for_target(config_defaults, combined_dc_names, combined_schema)
        _validate_config_against_schema(resolved_for_check, combined_schema, source=config_source)

    raw_init_kwargs = {
        k[len(init_prefix):]: raw_ns.pop(k)
        for k in list(raw_ns.keys())
        if k.startswith(init_prefix)
    }
    init_kwargs = _apply_post_conversions(
        {f'{init_prefix}{k}': v for k, v in raw_init_kwargs.items()},
        init_specs,
    )
    init_kwargs = {k[len(init_prefix):]: v for k, v in init_kwargs.items()}
    init_kwargs = _reconstruct_dataclasses(init_kwargs, init_dc_plans, prefix_strip=init_prefix)

    method_kwargs = _apply_post_conversions(raw_ns, specs)
    method_kwargs = _reconstruct_dataclasses(method_kwargs, dc_plans)
    resolved_all = {**init_kwargs, **method_kwargs} if init_kwargs else method_kwargs

    git_sha, git_dirty = _git_metadata()
    exec_argv = _build_exec_argv(prog, raw_args)
    ctx = RunContext(
        target_name=target_name,
        argv=raw_args,
        resolved_kwargs=resolved_all,
        command_str=shlex.join(exec_argv),
        started_at=datetime.now(timezone.utc).isoformat(),
        exec_argv=exec_argv,
        git_commit=git_sha,
        git_dirty=git_dirty,
    )
    if dry_run:
        print(json.dumps(asdict(ctx), indent=2, default=json_default))
        return None
    if debug_mode:
        print(f"[debug-cli] Invoking '{target_name}' ({call_kind}) with: {resolved_all}")

    t0 = time.perf_counter()
    started_hooks: list[CliHook] = []

    def _finish_error_hooks(exc_obj: Exception) -> None:
        for hook in reversed(started_hooks):
            try:
                hook.on_error(ctx, exc_obj)
            except Exception as hook_exc:
                print(f'Warning: CliHook.on_error failed: {hook_exc}', file=sys.stderr)

    try:
        for hook in hooks:
            hook.on_start(ctx)
            started_hooks.append(hook)

        call_kwargs = dict(method_kwargs)
        for p_name, p_type in injected_params.items():
            call_kwargs[p_name] = injected_map[p_type]()

        if call_kind == 'instance' and owner_cls is not None:
            init_call_kwargs = dict(init_kwargs)
            for p_name, p_type in init_injected.items():
                init_call_kwargs[p_name] = injected_map[p_type]()
            init_pos, init_kw = _split_call_args(owner_cls.__init__, init_call_kwargs, skip_first=True)
            instance = owner_cls(*init_pos, **init_kw)
            bound_method = getattr(instance, target_name)
            m_pos, m_kw = _split_call_args(bound_method, call_kwargs)
            result = bound_method(*m_pos, **m_kw)
        else:
            f_pos, f_kw = _split_call_args(target_func, call_kwargs)
            result = target_func(*f_pos, **f_kw)

        ctx.duration_s = round(time.perf_counter() - t0, 4)
        ctx.status = 'success'
        for hook in started_hooks:
            hook.on_success(ctx, result)
        return result
    except Exception as exc:
        ctx.duration_s = round(time.perf_counter() - t0, 4)
        ctx.status = 'error'
        ctx.error = f'{type(exc).__name__}: {exc}'
        _finish_error_hooks(exc)
        if debug_mode:
            print(f"[debug-cli] Execution error in '{target_name}':", file=sys.stderr)
            raise
        print(f'Error: {exc}', file=sys.stderr)
        sys.exit(1)
    except BaseException as base_exc:
        ctx.duration_s = round(time.perf_counter() - t0, 4)
        if isinstance(base_exc, SystemExit) and base_exc.code in (None, 0):
            ctx.status = 'success'
            for hook in started_hooks:
                hook.on_success(ctx, None)
            raise
        ctx.status = 'error'
        ctx.error = f'{type(base_exc).__name__}: {base_exc}'
        _finish_error_hooks(RuntimeError(ctx.error))
        raise