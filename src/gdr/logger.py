from __future__ import annotations
import logging
import sys
from pathlib import Path
from typing import Callable, Iterable, Optional
from .paths import default_run_name, outputs_dir

FILE_LOG_FORMAT = '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
CONSOLE_LOG_FORMAT = '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
DATE_FORMAT = '%H:%M:%S'

DEFAULT_QUIET_LOGGERS: tuple[str, ...] = (
    'urllib3',
    'httpx',
    'httpcore',
    'filelock',
    'fsspec',
    'matplotlib',
    'PIL',
    'asyncio',
)


def _default_output_dir() -> Path:
    return outputs_dir(default_run_name()).resolve()


def get_logger(
    name: str,
    log_dir: Optional[Path] = None,
    filename: Optional[str] = None,
    level: int = logging.INFO,
    console: bool = True,
    mode: str = 'a',
    default_dir_fn: Callable[[], Path] = _default_output_dir,
) -> tuple[logging.Logger, Path]:
    resolved_dir = Path(log_dir).resolve() if log_dir is not None else default_dir_fn().resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    log_path = (resolved_dir / f'{filename or name}.log').resolve()

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    formatter = logging.Formatter(FILE_LOG_FORMAT)

    for handler in logger.handlers:
        handler.setLevel(level)

    if console:
        has_stream = any(
            isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
            for h in logger.handlers
        )
        if not has_stream:
            sh = logging.StreamHandler(sys.stderr)
            sh.setLevel(level)
            sh.setFormatter(logging.Formatter(CONSOLE_LOG_FORMAT, datefmt=DATE_FORMAT))
            logger.addHandler(sh)

    has_file = any(
        isinstance(h, logging.FileHandler) and Path(h.baseFilename).resolve() == log_path
        for h in logger.handlers
    )
    if not has_file:
        fh = logging.FileHandler(log_path, mode=mode, encoding='utf-8')
        fh.setLevel(level)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return (logger, resolved_dir)


class RunLogScope:
    """Attaches a run FileHandler (and optional StreamHandler) to the root logger cleanly."""

    def __init__(
        self,
        log_path: Path,
        *,
        level: int = logging.INFO,
        console: bool = True,
        quiet_loggers: Iterable[str] = DEFAULT_QUIET_LOGGERS,
        mode: str = 'a',
    ) -> None:
        self.log_path = Path(log_path).resolve()
        self.level = level
        self.console = console
        self.quiet_loggers = tuple(quiet_loggers)
        self.mode = mode
        self._added_handlers: list[logging.Handler] = []
        self._prev_root_level: int | None = None
        self._prev_quiet_levels: dict[str, int] = {}

    def enter(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        root = logging.getLogger()
        self._prev_root_level = root.level
        if root.level == logging.NOTSET or root.level > self.level:
            root.setLevel(self.level)

        fh = logging.FileHandler(self.log_path, mode=self.mode, encoding='utf-8')
        fh.setLevel(self.level)
        fh.setFormatter(logging.Formatter(FILE_LOG_FORMAT))
        root.addHandler(fh)
        self._added_handlers.append(fh)

        if self.console:
            has_stream = any(
                isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
                for h in root.handlers
            )
            if not has_stream:
                sh = logging.StreamHandler(sys.stderr)
                sh.setLevel(self.level)
                sh.setFormatter(logging.Formatter(CONSOLE_LOG_FORMAT, datefmt=DATE_FORMAT))
                root.addHandler(sh)
                self._added_handlers.append(sh)

        for q_name in self.quiet_loggers:
            q_logger = logging.getLogger(q_name)
            self._prev_quiet_levels[q_name] = q_logger.level
            if q_logger.level == logging.NOTSET or q_logger.level < logging.WARNING:
                q_logger.setLevel(logging.WARNING)

    def exit(self) -> None:
        root = logging.getLogger()
        for handler in self._added_handlers:
            try:
                handler.flush()
                handler.close()
            finally:
                root.removeHandler(handler)
        self._added_handlers.clear()

        if self._prev_root_level is not None:
            root.setLevel(self._prev_root_level)
            self._prev_root_level = None

        for (q_name, prev_lvl) in self._prev_quiet_levels.items():
            logging.getLogger(q_name).setLevel(prev_lvl)
        self._prev_quiet_levels.clear()