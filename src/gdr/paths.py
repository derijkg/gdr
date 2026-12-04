from __future__ import annotations
import json
import os
import sys
from pathlib import Path
from typing import Any

_ROOT_MARKERS: tuple[str, ...] = ('.gdr', '.git', 'pyproject.toml')
_IGNORED_ARGV0_STEMS: frozenset[str] = frozenset({'', '-c', '-m', 'pytest', 'ipykernel_launcher', '__main__'})


def _walk_up_for_marker(start: Path, markers: tuple[str, ...]) -> Path | None:
    cur = start.resolve()
    if cur.is_file():
        cur = cur.parent
    for candidate in (cur, *cur.parents):
        if any((candidate / m).exists() for m in markers):
            return candidate
    return None


def find_project_root(
    start: Path | str | None = None,
    *,
    env_var: str = 'GDR_ROOT',
    markers: tuple[str, ...] = _ROOT_MARKERS,
) -> Path:
    env_override = os.environ.get(env_var)
    if env_override:
        return Path(env_override).expanduser().resolve()

    if start is not None:
        found = _walk_up_for_marker(Path(start), markers)
        if found is not None:
            return found

    found_cwd = _walk_up_for_marker(Path.cwd(), markers)
    if found_cwd is not None:
        return found_cwd

    if sys.argv and sys.argv[0]:
        argv_path = Path(sys.argv[0])
        if argv_path.exists():
            found_script = _walk_up_for_marker(argv_path, markers)
            if found_script is not None:
                return found_script

    return Path.cwd().resolve()


def workspace_path(*parts: str | Path, root: Path | str | None = None) -> Path:
    base = Path(root).resolve() if root is not None else find_project_root()
    return base.joinpath(*parts)


def outputs_dir(name: str | None = None, *, root: Path | str | None = None) -> Path:
    base = workspace_path('outputs', root=root)
    return base / name if name else base


def default_run_name() -> str:
    if sys.argv and sys.argv[0]:
        stem = Path(sys.argv[0]).stem
        if stem not in _IGNORED_ARGV0_STEMS:
            return stem
    return 'interactive'


def _resolve_latest_pointer(parent: Path) -> Path | None:
    symlink_path = parent / 'latest'
    if symlink_path.is_symlink() or symlink_path.is_dir():
        resolved = symlink_path.resolve()
        if resolved.is_dir():
            return resolved
    pointer = parent / 'latest_run.txt'
    if pointer.exists():
        raw = pointer.read_text(encoding='utf-8').strip()
        if raw:
            target = Path(raw)
            if not target.is_absolute():
                target = (parent / target).resolve()
            if target.is_dir():
                return target
    return None


def latest_run_dir(
    name: str | None = None,
    *,
    base_dir: Path | str | None = None,
    root: Path | str | None = None,
) -> Path | None:
    if base_dir is not None:
        parent = Path(base_dir).resolve()
        return _resolve_latest_pointer(parent)

    if name is not None:
        return _resolve_latest_pointer(outputs_dir(name, root=root))

    runs = list_runs(root=root, limit=1)
    return runs[0] if runs else None


def list_runs(
    name: str | None = None,
    *,
    base_dir: Path | str | None = None,
    root: Path | str | None = None,
    limit: int | None = None,
) -> list[Path]:
    if base_dir is not None:
        search_roots = [Path(base_dir).resolve()]
    elif name is not None:
        search_roots = [outputs_dir(name, root=root)]
    else:
        out_root = outputs_dir(root=root)
        search_roots = [p for p in out_root.iterdir() if p.is_dir()] if out_root.is_dir() else []

    run_dirs: list[Path] = []
    for sr in search_roots:
        if not sr.is_dir():
            continue
        for child in sr.iterdir():
            if child.name == 'latest' or not child.is_dir():
                continue
            if (child / 'manifest.json').is_file():
                run_dirs.append(child.resolve())

    run_dirs.sort(key=lambda p: p.name, reverse=True)
    return run_dirs[:limit] if limit is not None else run_dirs


def load_manifest(run_dir: Path | str) -> dict[str, Any]:
    path = Path(run_dir).resolve() / 'manifest.json'
    if not path.is_file():
        raise FileNotFoundError(f'No manifest.json found in {path.parent}')
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError(f'Invalid manifest.json format in {path}')
    return data


def latest_artifact(
    run_name: str,
    label: str,
    *,
    base_dir: Path | str | None = None,
    root: Path | str | None = None,
) -> Path:
    run_dir = latest_run_dir(run_name, base_dir=base_dir, root=root)
    if run_dir is None:
        raise FileNotFoundError(f'No runs found for {run_name!r}.')
    manifest = load_manifest(run_dir)
    artifacts = manifest.get('artifacts', {})
    if label not in artifacts:
        available = ', '.join(sorted(artifacts)) or '<none>'
        raise KeyError(f'Artifact {label!r} not found in {run_dir} (available: {available}).')
    return Path(artifacts[label])