from __future__ import annotations

import ctypes
import json
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Any

from .cli import auto_cli
from .paths import find_project_root, latest_run_dir, list_runs, load_manifest
from .repro import collect_environment, git_metadata
from .tools.export import export

_STARTER_EXAMPLE = '''from __future__ import annotations
import logging
from dataclasses import dataclass
from gdr import RunSession, run_cli

log = logging.getLogger(__name__)


@dataclass
class ExampleConfig:
    seed: int = 42
    message: str = "hello from gdr"
    steps: int = 3


def main(run: RunSession, cfg: ExampleConfig) -> None:
    run.seed(cfg.seed)
    log.info("Running in %s", run.out_dir)
    with run.step("work"):
        for i in range(1, cfg.steps + 1):
            log.info("step %d/%d: %s", i, cfg.steps, cfg.message)
        out_file = run.path("result.txt")
        out_file.write_text(cfg.message + "\\n", encoding="utf-8")
        run.register_artifact("result", out_file)
        run.record_metrics("summary", {"steps": cfg.steps})


if __name__ == "__main__":
    run_cli(main)
'''

_STARTER_TOML = '''seed = 42
message = "hello from config"
steps = 5
'''


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == 'win32':
        PROCESS_QUERY_LIMITED_INFORMATION = 4096
        STILL_ACTIVE = 259
        ERROR_ACCESS_DENIED = 5
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return ctypes.get_last_error() == ERROR_ACCESS_DENIED
        try:
            exit_code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _display_status(manifest: dict[str, Any]) -> str:
    status = str(manifest.get('status', '?'))
    if status != 'running':
        return status
    pid = manifest.get('pid')
    host = manifest.get('hostname')
    cur_host = platform.node() or None
    if isinstance(pid, int) and not isinstance(pid, bool) and (host is None or host == cur_host):
        if not _is_pid_alive(pid):
            return 'stale'
    return status


def _resolve_run_dir(target: str | None) -> Path:
    if target is None:
        run_dir = latest_run_dir()
        if run_dir is None:
            raise FileNotFoundError(f"No runs found under {find_project_root() / 'outputs'}.")
        return run_dir
    candidate = Path(target)
    if candidate.is_dir() and (candidate / 'manifest.json').is_file():
        return candidate.resolve()
    run_dir = latest_run_dir(target)
    if run_dir is not None:
        return run_dir
    for p in list_runs():
        if target in p.name:
            return p
    raise FileNotFoundError(f'Could not resolve run directory or run name: {target!r}')


def _diff_dicts(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    changed: dict[str, dict[str, Any]] = {}
    for k in sorted(set(a) | set(b)):
        if k not in a:
            changed[k] = {'from': None, 'to': b[k], 'change': 'added'}
        elif k not in b:
            changed[k] = {'from': a[k], 'to': None, 'change': 'removed'}
        elif a[k] != b[k]:
            if isinstance(a[k], dict) and isinstance(b[k], dict):
                sub = _diff_dicts(a[k], b[k])
                if sub:
                    changed[k] = sub
            else:
                changed[k] = {'from': a[k], 'to': b[k]}
    return changed


def init(
    path: Annotated[Path, 'Target directory for the workspace'] = Path('.'),
    /,
    name: Annotated[str | None, 'Python package name under src/'] = None,
    force: Annotated[bool, 'Overwrite starter example files if they already exist'] = False,
) -> None:
    root = path.resolve()
    pkg_name = (name or root.name).replace('-', '_').lower()
    for rel in ('configs', 'data', 'scripts', f'src/{pkg_name}', 'tests', 'outputs'):
        (root / rel).mkdir(parents=True, exist_ok=True)
    marker = root / '.gdr'
    if not marker.exists() or force:
        marker.write_text(f'project = "{pkg_name}"\n', encoding='utf-8')
    pkg_init = root / 'src' / pkg_name / '__init__.py'
    if not pkg_init.exists():
        pkg_init.write_text('from __future__ import annotations\n', encoding='utf-8')
    example_py = root / 'scripts' / 'example.py'
    if not example_py.exists() or force:
        example_py.write_text(_STARTER_EXAMPLE, encoding='utf-8')
    example_toml = root / 'configs' / 'example.toml'
    if not example_toml.exists() or force:
        example_toml.write_text(_STARTER_TOML, encoding='utf-8')
    gitignore = root / '.gitignore'
    existing_lines = gitignore.read_text(encoding='utf-8').splitlines() if gitignore.exists() else []
    needed = ['outputs/', '.venv/', '__pycache__/', '*.pyc']
    to_add = [line for line in needed if line not in existing_lines]
    if to_add:
        with gitignore.open('a', encoding='utf-8') as fh:
            if existing_lines and existing_lines[-1].strip():
                fh.write('\n')
            fh.write('\n'.join(to_add) + '\n')
    print(f'Initialized gdr workspace in {root}')
    print('Try: python scripts/example.py --from-config-cli configs/example.toml')


def runs(
    name: Annotated[str | None, 'Filter by run/script name'] = None,
    limit: Annotated[int, 'Maximum number of runs to display'] = 20,
    status: Annotated[str | None, 'Filter by status (running, success, error, stale, corrupt)'] = None,
) -> None:
    found = list_runs(name=name)
    if not found:
        print(f"No runs found in {find_project_root() / 'outputs'}")
        return
    shown = 0
    print(f"{'NAME':<18} {'RUN_ID':<24} {'STATUS':<10} {'DUR(s)':<9} {'GIT':<10}")
    print('-' * 75)
    for r_dir in found:
        try:
            m = load_manifest(r_dir)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            if status and status != 'corrupt':
                continue
            r_name = r_dir.parent.name[:17]
            r_id = r_dir.name[:23]
            print(f'{r_name:<18} {r_id:<24} {"corrupt":<10} {"-":<9} {"-":<10}')
            print(f'Warning: failed to read manifest in {r_dir}: {exc}', file=sys.stderr)
            shown += 1
            if shown >= limit:
                break
            continue
        r_status = _display_status(m)
        if status and r_status != status:
            continue
        r_name = str(m.get('name', r_dir.parent.name))[:17]
        r_id = str(m.get('run_id', r_dir.name))[:23]
        dur = m.get('duration_s')
        dur_str = f'{dur:.2f}' if isinstance(dur, (int, float)) else '-'
        sha = m.get('git_commit') or '-'
        dirty = '*' if m.get('git_dirty') else ''
        print(f'{r_name:<18} {r_id:<24} {r_status:<10} {dur_str:<9} {sha + dirty:<10}')
        shown += 1
        if shown >= limit:
            break


def inspect(target: Annotated[str | None, 'Run name, run directory, or run ID'] = None, /) -> None:
    run_dir = _resolve_run_dir(target)
    manifest = load_manifest(run_dir)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def diff(
    run_a: Annotated[str, 'Baseline run name, directory, or run ID'],
    run_b: Annotated[str, 'Comparison run name, directory, or run ID'],
    /,
) -> None:
    dir_a = _resolve_run_dir(run_a)
    dir_b = _resolve_run_dir(run_b)
    ma = load_manifest(dir_a)
    mb = load_manifest(dir_b)
    summary = {
        'run_a': {'run_id': ma.get('run_id'), 'status': _display_status(ma), 'git_commit': ma.get('git_commit'), 'git_dirty': ma.get('git_dirty'), 'duration_s': ma.get('duration_s')},
        'run_b': {'run_id': mb.get('run_id'), 'status': _display_status(mb), 'git_commit': mb.get('git_commit'), 'git_dirty': mb.get('git_dirty'), 'duration_s': mb.get('duration_s')},
        'params_diff': _diff_dicts(ma.get('resolved_kwargs', {}), mb.get('resolved_kwargs', {})),
        'metrics_diff': _diff_dicts(ma.get('metrics', {}), mb.get('metrics', {})),
        'artifacts_diff': _diff_dicts(ma.get('artifacts', {}), mb.get('artifacts', {})),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def logs(
    target: Annotated[str | None, 'Run name, run directory, or run ID'] = None,
    /,
    tail: Annotated[int | None, 'Only show the last N lines'] = None,
) -> None:
    run_dir = _resolve_run_dir(target)
    manifest = load_manifest(run_dir)
    name = manifest.get('name', run_dir.parent.name)
    log_file = run_dir / f'{name}.log'
    if not log_file.is_file():
        candidates = sorted(run_dir.glob('*.log'))
        if not candidates:
            raise FileNotFoundError(f'No .log file found in {run_dir}')
        log_file = candidates[0]
    lines = log_file.read_text(encoding='utf-8').splitlines()
    if tail is not None and tail > 0:
        lines = lines[-tail:]
    print('\n'.join(lines))


def replay(
    target: Annotated[str | None, 'Run name, run directory, or run ID'] = None,
    /,
    execute: Annotated[bool, 'Actually run the recorded command (default prints only)'] = False,
) -> None:
    run_dir = _resolve_run_dir(target)
    manifest = load_manifest(run_dir)
    argv = manifest.get('argv')
    cmd = manifest.get('command_str')
    if not argv and not cmd:
        raise ValueError(f'Manifest in {run_dir} has no recorded argv or command_str.')
    cur_sha, cur_dirty = git_metadata(cwd=find_project_root())
    rec_sha, rec_dirty = (manifest.get('git_commit'), manifest.get('git_dirty'))
    if cur_sha != rec_sha or cur_dirty != rec_dirty:
        print(f'Warning: git state differs (recorded={rec_sha} dirty={rec_dirty}, current={cur_sha} dirty={cur_dirty})')
    print(f"Command: {cmd or shlex.join(argv)}")
    if execute:
        exec_args = list(argv) if isinstance(argv, list) and argv else shlex.split(str(cmd), posix=os.name != 'nt')
        subprocess.run(exec_args, check=True)


def doctor() -> None:
    root = find_project_root()
    sha, dirty = git_metadata(cwd=root)
    info = {
        'project_root': str(root),
        'outputs_dir': str(root / 'outputs'),
        'git_commit': sha,
        'git_dirty': dirty,
        'environment': collect_environment(probe_gpu=True),
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))


def main() -> None:
    auto_cli([init, runs, inspect, diff, logs, replay, doctor, export], prog='gdr')


if __name__ == '__main__':
    main()