from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import os
import platform
import shlex
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

from .cli import CliHook, RunContext, auto_cli, json_default
from .logger import DEFAULT_QUIET_LOGGERS, RunLogScope
from .paths import outputs_dir
from .repro import collect_environment, git_metadata as _git_metadata, seed_everything


class NoActiveRunError(RuntimeError):
    pass


def _atomic_write_text(path: Path, content: str, *, encoding: str = 'utf-8') -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'w', encoding=encoding) as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _update_latest_symlink(parent_dir: Path, run_dir: Path) -> None:
    symlink_path = parent_dir / 'latest'
    tmp_link = parent_dir / f'.latest.{uuid.uuid4().hex[:6]}.tmp'
    try:
        os.symlink(run_dir.name, tmp_link)
        os.replace(tmp_link, symlink_path)
    except OSError:
        tmp_link.unlink(missing_ok=True)


def _default_exec_argv() -> list[str]:
    if not sys.argv:
        return [sys.executable]
    argv0 = sys.argv[0]
    p = Path(argv0)
    if p.exists():
        resolved = str(p.resolve())
        if p.suffix.lower() == '.py':
            return [sys.executable, resolved, *sys.argv[1:]]
        return [resolved, *sys.argv[1:]]
    return [sys.executable, *sys.argv]


@dataclass
class RunManifest:
    run_id: str
    name: str
    started_at: str
    out_dir: str
    pid: int | None = None
    hostname: str | None = None
    command_str: str | None = None
    argv: list[str] | None = None
    resolved_kwargs: dict[str, Any] = field(default_factory=dict)
    git_commit: str | None = None
    git_dirty: bool | None = None
    environment: dict[str, Any] = field(default_factory=dict)
    status: str = 'running'
    duration_s: float | None = None
    error: str | None = None
    steps: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)


_ACTIVE_SESSION: contextvars.ContextVar[RunSession | None] = contextvars.ContextVar('_ACTIVE_SESSION', default=None)


def active_session() -> RunSession | None:
    return _ACTIVE_SESSION.get()


def current_run() -> RunSession:
    session = _ACTIVE_SESSION.get()
    if session is None:
        raise NoActiveRunError('No active RunSession. Run via gdr.run_cli(...) or enter `with RunSession(...):`.')
    return session


def run_path(*parts: str | Path) -> Path:
    return current_run().path(*parts)


class RunSession:
    def __init__(
        self,
        name: str,
        *,
        params: dict[str, Any] | None = None,
        out_dir: Path | None = None,
        base_dir: Path | None = None,
        root: Path | None = None,
        timestamped: bool = True,
        command_str: str | None = None,
        argv: Sequence[str] | None = None,
        started_at: str | None = None,
        git_commit: str | None = None,
        git_dirty: bool | None = None,
        skip_git: bool = False,
        skip_env: bool = False,
        level: int = logging.INFO,
        console: bool = True,
        capture_root_logging: bool = True,
        quiet_loggers: Iterable[str] = DEFAULT_QUIET_LOGGERS,
    ) -> None:
        self.name = name
        self.timestamped = timestamped
        self.level = level
        self.console = console
        self.capture_root_logging = capture_root_logging
        self.quiet_loggers = tuple(quiet_loggers)

        now_utc = datetime.now(timezone.utc)
        self.run_id = f"{now_utc.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        if out_dir is not None:
            self.out_dir = Path(out_dir).resolve()
            self._parent_dir: Path | None = None
        else:
            parent = Path(base_dir).resolve() if base_dir is not None else outputs_dir(name, root=root).resolve()
            self._parent_dir = parent
            self.out_dir = parent / self.run_id if timestamped else parent
        self.out_dir.mkdir(parents=True, exist_ok=True)

        if git_commit is None and git_dirty is None and not skip_git:
            git_commit, git_dirty = _git_metadata(cwd=root)
        env_snapshot = {} if skip_env else collect_environment()
        resolved_argv = list(argv) if argv is not None else _default_exec_argv()

        self.manifest = RunManifest(
            run_id=self.run_id,
            name=name,
            started_at=started_at or now_utc.isoformat(),
            out_dir=str(self.out_dir),
            pid=os.getpid(),
            hostname=platform.node() or None,
            command_str=command_str or shlex.join(resolved_argv),
            argv=resolved_argv,
            resolved_kwargs=dict(params or {}),
            git_commit=git_commit,
            git_dirty=git_dirty,
            environment=env_snapshot,
        )
        self.logger: logging.Logger | None = None
        self._log_scope: RunLogScope | None = None
        self._token: contextvars.Token[RunSession | None] | None = None
        self._t0: float = 0.0

    def path(self, *parts: str | Path) -> Path:
        target = self.out_dir.joinpath(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def seed(
        self,
        seed: int,
        *,
        deterministic_torch: bool = False,
        include_unloaded: bool = False,
    ) -> dict[str, Any]:
        info = seed_everything(
            seed,
            deterministic_torch=deterministic_torch,
            include_unloaded=include_unloaded,
        )
        if self.logger:
            self.logger.info(
                'Seeded=%d (deterministic_torch=%s, targets=%s)',
                seed,
                deterministic_torch,
                info['targets'],
            )
        self.record_metrics('repro', info)
        return info

    def register_artifact(self, label: str, path: Path | str, *, flush: bool = True) -> Path:
        resolved = Path(path).resolve()
        self.manifest.artifacts[label] = str(resolved)
        if flush:
            self.write_manifest()
        return resolved

    def record_metrics(
        self,
        section: str,
        values: dict[str, Any],
        *,
        merge: bool = True,
        flush: bool = True,
    ) -> None:
        if merge and isinstance(self.manifest.metrics.get(section), dict):
            self.manifest.metrics[section] = {**self.manifest.metrics[section], **values}
        else:
            self.manifest.metrics[section] = dict(values)
        if flush:
            self.write_manifest()

    @contextlib.contextmanager
    def step(self, step_name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        if self.logger:
            self.logger.info('--- STEP START: %s ---', step_name)
        entry: dict[str, Any] = {'name': step_name, 'status': 'running'}
        self.manifest.steps.append(entry)
        try:
            yield
        except Exception as exc:
            entry['duration_s'] = round(time.perf_counter() - t0, 4)
            entry['status'] = 'error'
            entry['error'] = f'{type(exc).__name__}: {exc}'
            if self.logger:
                self.logger.error('--- STEP FAILED: %s (%.2fs) ---', step_name, entry['duration_s'])
            raise
        else:
            entry['duration_s'] = round(time.perf_counter() - t0, 4)
            entry['status'] = 'success'
            if self.logger:
                self.logger.info('--- STEP DONE: %s (%.2fs) ---', step_name, entry['duration_s'])
        finally:
            self.write_manifest()

    def write_manifest(self) -> Path:
        path = self.out_dir / 'manifest.json'
        _atomic_write_text(path, json.dumps(asdict(self.manifest), indent=2, default=json_default))
        if self._parent_dir is not None and self.timestamped:
            _atomic_write_text(self._parent_dir / 'latest_run.txt', str(self.out_dir))
            _update_latest_symlink(self._parent_dir, self.out_dir)
        return path

    def __enter__(self) -> RunSession:
        self._t0 = time.perf_counter()
        log_path = self.out_dir / f'{self.name}.log'
        if self.capture_root_logging:
            self._log_scope = RunLogScope(
                log_path,
                level=self.level,
                console=self.console,
                quiet_loggers=self.quiet_loggers,
            )
            self._log_scope.enter()
            self.logger = logging.getLogger(f'gdr.run.{self.name}')
            self.logger.setLevel(self.level)
        else:
            from .logger import get_logger

            self.logger, _ = get_logger(
                f'gdr.run.{self.name}.{self.run_id}',
                log_dir=self.out_dir,
                filename=self.name,
                level=self.level,
                console=self.console,
            )
        self._token = _ACTIVE_SESSION.set(self)
        self.logger.info('=== RUN START: %s (id=%s) ===', self.name, self.run_id)
        if self.manifest.command_str:
            self.logger.info('Command: %s', self.manifest.command_str)
        self.logger.info('Git: %s (dirty=%s)', self.manifest.git_commit, self.manifest.git_dirty)
        if self.manifest.resolved_kwargs:
            self.logger.info('Params: %s', json.dumps(self.manifest.resolved_kwargs, default=json_default))
        self.write_manifest()
        return self

    def __exit__(self, exc_type: Any, exc: BaseException | None, tb: Any) -> bool:
        self.manifest.duration_s = round(time.perf_counter() - self._t0, 4)
        if exc is None:
            self.manifest.status = 'success'
            if self.logger:
                self.logger.info('=== RUN SUCCESS (%.2fs) ===', self.manifest.duration_s)
        else:
            self.manifest.status = 'error'
            self.manifest.error = f'{type(exc).__name__}: {exc}'
            if self.logger:
                self.logger.exception('=== RUN FAILED (%.2fs): %s ===', self.manifest.duration_s, exc)
        try:
            self.write_manifest()
        finally:
            if self._log_scope is not None:
                self._log_scope.exit()
                self._log_scope = None
            elif self.logger is not None:
                for handler in list(self.logger.handlers):
                    try:
                        handler.flush()
                        handler.close()
                    finally:
                        self.logger.removeHandler(handler)
            if self._token is not None:
                _ACTIVE_SESSION.reset(self._token)
        return False


class SessionHook:
    def __init__(
        self,
        *,
        out_dir: Path | None = None,
        base_dir: Path | None = None,
        root: Path | None = None,
        timestamped: bool = True,
        name: str | None = None,
        capture_root_logging: bool = True,
    ) -> None:
        self.out_dir = out_dir
        self.base_dir = base_dir
        self.root = root
        self.timestamped = timestamped
        self.name = name
        self.capture_root_logging = capture_root_logging
        self._session: RunSession | None = None

    def on_start(self, ctx: RunContext) -> None:
        if active_session() is not None:
            return
        self._session = RunSession(
            self.name or ctx.target_name,
            params=ctx.resolved_kwargs,
            out_dir=self.out_dir,
            base_dir=self.base_dir,
            root=self.root,
            timestamped=self.timestamped,
            command_str=ctx.command_str,
            argv=ctx.exec_argv or None,
            started_at=ctx.started_at,
            git_commit=ctx.git_commit,
            git_dirty=ctx.git_dirty,
            skip_git=True,
            capture_root_logging=self.capture_root_logging,
        )
        self._session.__enter__()
        ctx.extra['out_dir'] = str(self._session.out_dir)
        ctx.extra['run_id'] = self._session.run_id

    def on_success(self, ctx: RunContext, result: Any) -> None:
        if self._session is not None:
            self._session.__exit__(None, None, None)
            self._session = None

    def on_error(self, ctx: RunContext, exc: Exception) -> None:
        if self._session is not None:
            self._session.__exit__(type(exc), exc, exc.__traceback__)
            self._session = None


def run_cli(
    targets: Callable[..., Any] | Sequence[Callable[..., Any]] | type | Any,
    *,
    out_dir: Path | None = None,
    base_dir: Path | None = None,
    root: Path | None = None,
    timestamped: bool = True,
    capture_root_logging: bool = True,
    hooks: Sequence[CliHook] = (),
    **kwargs: Any,
) -> Any:
    all_hooks = [
        SessionHook(
            out_dir=out_dir,
            base_dir=base_dir,
            root=root,
            timestamped=timestamped,
            capture_root_logging=capture_root_logging,
        ),
        *hooks,
    ]
    return auto_cli(targets, hooks=all_hooks, injected={RunSession: current_run}, **kwargs)