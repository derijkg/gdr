from __future__ import annotations

import importlib.metadata
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

from .paths import find_project_root

DEFAULT_TRACKED_PACKAGES: tuple[str, ...] = (
    'numpy',
    'pyarrow',
    'torch',
    'transformers',
    'datasets',
    'tokenizers',
    'accelerate',
    'vllm',
    'scikit-learn',
    'nltk',
    'langdetect',
)

DEFAULT_TRACKED_ENV_VARS: tuple[str, ...] = (
    'CUDA_VISIBLE_DEVICES',
    'HIP_VISIBLE_DEVICES',
    'SLURM_JOB_ID',
    'SLURM_PROCID',
    'LOCAL_RANK',
    'RANK',
    'WORLD_SIZE',
    'HF_HOME',
    'TOKENIZERS_PARALLELISM',
    'GDR_ROOT',
)


def git_metadata(*, cwd: Path | str | None = None) -> tuple[str | None, bool | None]:
    target_cwd = Path(cwd).resolve() if cwd is not None else find_project_root()
    try:
        sha = subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=target_cwd,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ['git', 'status', '--porcelain'],
                cwd=target_cwd,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
        )
        return (sha, dirty)
    except Exception:
        return (None, None)


def seed_everything(
    seed: int,
    *,
    deterministic_torch: bool = False,
    include_unloaded: bool = False,
) -> dict[str, Any]:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f'seed must be an int, got {type(seed).__name__}')
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    seeded: list[str] = ['python']
    if include_unloaded or 'numpy' in sys.modules:
        try:
            import numpy as np

            np.random.seed(seed)
            seeded.append('numpy')
        except ImportError:
            pass
    if include_unloaded or 'torch' in sys.modules:
        try:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
                seeded.append('torch.cuda')
            if hasattr(torch, 'mps') and torch.mps.is_available():
                torch.mps.manual_seed(seed)
                seeded.append('torch.mps')
            seeded.append('torch')
            if deterministic_torch:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
                torch.use_deterministic_algorithms(True, warn_only=True)
        except ImportError:
            pass
    return {'seed': seed, 'deterministic_torch': deterministic_torch, 'targets': seeded}


def collect_environment(
    *,
    packages: Sequence[str] = DEFAULT_TRACKED_PACKAGES,
    env_vars: Sequence[str] = DEFAULT_TRACKED_ENV_VARS,
    probe_gpu: bool = False,
) -> dict[str, Any]:
    pkg_versions: dict[str, str] = {}
    for pkg in packages:
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    env_snapshot = {k: os.environ[k] for k in env_vars if k in os.environ}
    info: dict[str, Any] = {
        'python': sys.version.split()[0],
        'platform': platform.platform(),
        'cpu_count': os.cpu_count(),
        'packages': pkg_versions,
        'env': env_snapshot,
    }
    if probe_gpu or 'torch' in sys.modules:
        try:
            import torch

            cuda_ok = bool(torch.cuda.is_available())
            gpu_info: dict[str, Any] = {
                'cuda_available': cuda_ok,
                'cuda_version': getattr(torch.version, 'cuda', None),
                'device_count': torch.cuda.device_count() if cuda_ok else 0,
            }
            if cuda_ok:
                gpu_info['devices'] = [
                    torch.cuda.get_device_name(i) for i in range(gpu_info['device_count'])
                ]
            info['torch_gpu'] = gpu_info
        except Exception as exc:
            info['torch_gpu'] = {'error': f'{type(exc).__name__}: {exc}'}
    return info