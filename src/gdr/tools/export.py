from __future__ import annotations

import ast
import json
import re
from collections import deque
from pathlib import Path
from typing import Annotated, Literal

from ..cli import auto_cli
from ..paths import find_project_root


class ExportError(ValueError):
    pass


ANY_DEPTH_EXCLUDE_DIRS: frozenset[str] = frozenset({
    '.git', '.venv', 'venv', 'env', 'ENV', '__pycache__', '.vscode', '.idea',
    '.ipynb_checkpoints', 'wandb', '.pytest_cache', '.ruff_cache', '.mypy_cache',
    'htmlcov', 'node_modules', '.eggs',
})
ROOT_ONLY_EXCLUDE_DIRS: frozenset[str] = frozenset({
    'outputs', 'output', 'output_new', 'output_tmp', 'data', 'data_static',
    'notebooks', 'checkpoints', 'checkpoints_tmp', 'best_model', 'evals',
    'old', 'experiments', 'cache', 'reports', 'build', 'dist',
})
EXCLUDE_DIR_PREFIXES: tuple[str, ...] = ('.tmp_optuna', '.tmp_', '__pycache__')
EXCLUDE_DIR_SUFFIXES: tuple[str, ...] = ('.egg-info',)
INCLUDE_EXTENSIONS: frozenset[str] = frozenset({'.py', '.sh', '.md', '.json', '.yaml', '.yml', '.toml', '.sql'})
EXCLUDE_FILES: frozenset[str] = frozenset({
    'codebase.md', 'codebase.xml', 'codebase.json', 'codebase.yaml',
    'codebase_linkage.md', 'codebase_linkage.json', 'codebase_linkage.xml', 'codebase_linkage.yaml',
    'evaluation_summary.json', '.DS_Store', 'Thumbs.db', 'README.md', 'TODO.md', 'profile_data.py',
})
EXCLUDE_FILE_PREFIXES: tuple[str, ...] = ('codebase_',)
IGNORED_CONSTANTS: frozenset[str] = frozenset({
    'PROJECT_ROOT', 'PROJECT_DIR', 'ROOT_DIR', 'CACHE_ROOT', 'CACHE_DIR',
    'INPUT_PATH', 'OUTPUT_DIR', 'OUTPUT_ROOT', 'DEFAULT_LOG_DIR',
    'DEFAULT_DATA_PATH', 'DEFAULT_FEATURES_DIR', '__all__',
})


def is_excluded_dir(name: str, *, include_tests: bool = False, is_root_child: bool = False) -> bool:
    if not include_tests and name == 'tests':
        return True
    if name in ANY_DEPTH_EXCLUDE_DIRS:
        return True
    if is_root_child and name in ROOT_ONLY_EXCLUDE_DIRS:
        return True
    if name.startswith(EXCLUDE_DIR_PREFIXES) or name.endswith(EXCLUDE_DIR_SUFFIXES):
        return True
    return False


def is_excluded_file(name: str) -> bool:
    return name in EXCLUDE_FILES or name.startswith(EXCLUDE_FILE_PREFIXES)


def is_excluded_path(rel_path: Path, *, include_tests: bool = False) -> bool:
    return any(
        is_excluded_dir(part, include_tests=include_tests, is_root_child=(idx == 0))
        for idx, part in enumerate(rel_path.parts[:-1])
    )


def get_all_valid_files(root_dir: Path, *, include_tests: bool = False) -> list[Path]:
    valid_files: list[Path] = []
    for path in sorted(root_dir.rglob('*')):
        if path.is_dir():
            continue
        rel = path.relative_to(root_dir)
        if is_excluded_path(rel, include_tests=include_tests):
            continue
        if path.suffix not in INCLUDE_EXTENSIONS or is_excluded_file(path.name):
            continue
        valid_files.append(path)
    return valid_files


def get_module_name_map(root_dir: Path, py_files: list[Path]) -> dict[str, Path]:
    mod_map: dict[str, Path] = {}
    for p in py_files:
        rel = p.relative_to(root_dir)
        parts = list(rel.with_suffix('').parts)
        if parts and parts[-1] == '__init__':
            parts = parts[:-1]
        if parts:
            mod_map['.'.join(parts)] = p
        if len(parts) > 1 and parts[0] in {'src', 'lib', 'app'}:
            mod_map['.'.join(parts[1:])] = p
    return mod_map


def resolve_import_path(
    import_entry: tuple[str, int],
    current_file: Path,
    root_dir: Path,
    module_map: dict[str, Path],
) -> Path | None:
    mod_name, level = import_entry
    if level > 0:
        current_dir = current_file.parent
        for _ in range(level - 1):
            if current_dir != root_dir:
                current_dir = current_dir.parent
        target_path = current_dir / (mod_name.replace('.', '/') + '.py') if mod_name else current_dir / '__init__.py'
        if target_path.exists() and target_path.is_file():
            return target_path
        target_dir = current_dir / mod_name.replace('.', '/')
        if (target_dir / '__init__.py').exists():
            return target_dir / '__init__.py'
        return None
    if mod_name in module_map:
        return module_map[mod_name]
    parts = mod_name.split('.')
    while len(parts) > 1:
        parts.pop()
        sub_mod = '.'.join(parts)
        if sub_mod in module_map:
            return module_map[sub_mod]
    return None


def get_clean_function_args(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    pos_args = list(getattr(node.args, 'posonlyargs', [])) + list(node.args.args)
    num_defaults = len(node.args.defaults)
    default_offset = len(pos_args) - num_defaults
    arg_strs: list[str] = []
    for idx, arg in enumerate(pos_args):
        if arg.arg in {'self', 'cls'}:
            continue
        name = arg.arg
        if idx >= default_offset:
            default_node = node.args.defaults[idx - default_offset]
            try:
                name += f'={ast.unparse(default_node)}'
            except Exception:
                pass
        arg_strs.append(name)
    if node.args.vararg:
        arg_strs.append(f'*{node.args.vararg.arg}')
    for idx, arg in enumerate(node.args.kwonlyargs):
        name = arg.arg
        if idx < len(node.args.kw_defaults) and node.args.kw_defaults[idx] is not None:
            try:
                name += f'={ast.unparse(node.args.kw_defaults[idx])}'
            except Exception:
                pass
        arg_strs.append(name)
    if node.args.kwarg:
        arg_strs.append(f'**{node.args.kwarg.arg}')
    return ', '.join(arg_strs)


def parse_compact_signatures(py_file: Path) -> dict[str, list]:
    try:
        source = py_file.read_text(encoding='utf-8')
        tree = ast.parse(source, filename=str(py_file))
    except Exception:
        return {'classes': [], 'functions': [], 'constants': []}
    classes = []
    functions = []
    constants = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append({'name': node.name, 'args': get_clean_function_args(node)})
        elif isinstance(node, ast.ClassDef):
            bases_str = ', '.join(ast.unparse(b) for b in node.bases) if node.bases else ''
            methods = [
                {'name': sub.name, 'args': get_clean_function_args(sub)}
                for sub in node.body
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            classes.append({'name': node.name, 'bases': bases_str, 'methods': methods})
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.isupper() and target.id not in IGNORED_CONSTANTS:
                    constants.append(target.id)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id.isupper() and node.target.id not in IGNORED_CONSTANTS:
                constants.append(node.target.id)
    return {'classes': classes, 'functions': functions, 'constants': sorted(set(constants))}


def _build_init_reexport_map(
    all_py_files: list[Path],
    root_dir: Path,
    module_map: dict[str, Path],
) -> dict[Path, dict[str, Path]]:
    reexports: dict[Path, dict[str, Path]] = {}
    for py_file in all_py_files:
        if py_file.name != '__init__.py':
            continue
        try:
            tree = ast.parse(py_file.read_text(encoding='utf-8'), filename=str(py_file))
        except Exception:
            continue
        sym_map: dict[str, Path] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ''
                level = node.level
                for alias in node.names:
                    comb = f'{mod}.{alias.name}' if mod else alias.name
                    target = resolve_import_path((comb, level), py_file, root_dir, module_map)
                    if not target:
                        target = resolve_import_path((mod, level), py_file, root_dir, module_map)
                    if target and target != py_file and target.name != '__init__.py':
                        exposed_name = alias.asname or alias.name
                        sym_map[exposed_name] = target
        if sym_map:
            reexports[py_file] = sym_map
    return reexports


def build_linkage_graph(root_dir: Path, all_py_files: list[Path]):
    module_map = get_module_name_map(root_dir, all_py_files)
    init_reexports = _build_init_reexport_map(all_py_files, root_dir, module_map)
    signatures = {}
    forward_deps: dict[Path, dict[Path, set[str]]] = {f: {} for f in all_py_files}
    reverse_deps: dict[Path, dict[Path, set[str]]] = {f: {} for f in all_py_files}

    def _add_edge(src: Path, dst: Path, sym: str) -> None:
        if dst in forward_deps and dst != src and dst.name != '__init__.py' and src.name != '__init__.py':
            forward_deps[src].setdefault(dst, set()).add(sym)
            reverse_deps[dst].setdefault(src, set()).add(sym)

    for py_file in all_py_files:
        signatures[py_file] = parse_compact_signatures(py_file)
        if py_file.name == '__init__.py':
            continue
        try:
            tree = ast.parse(py_file.read_text(encoding='utf-8'), filename=str(py_file))
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target = resolve_import_path((alias.name, 0), py_file, root_dir, module_map)
                    sym_name = alias.asname or alias.name
                    if target and target.name == '__init__.py' and target in init_reexports:
                        for sub_dst in set(init_reexports[target].values()):
                            _add_edge(py_file, sub_dst, sym_name)
                    elif target:
                        _add_edge(py_file, target, sym_name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ''
                level = node.level
                for alias in node.names:
                    comb = f'{mod}.{alias.name}' if mod else alias.name
                    target = resolve_import_path((comb, level), py_file, root_dir, module_map)
                    if target:
                        sym_name = '*'
                    else:
                        target = resolve_import_path((mod, level), py_file, root_dir, module_map)
                        sym_name = alias.name
                    if target and target.name == '__init__.py' and target in init_reexports:
                        reexp = init_reexports[target]
                        if alias.name == '*':
                            for exp_sym, sub_dst in reexp.items():
                                _add_edge(py_file, sub_dst, exp_sym)
                        elif alias.name in reexp:
                            _add_edge(py_file, reexp[alias.name], alias.name)
                    elif target:
                        _add_edge(py_file, target, sym_name)
    return (signatures, forward_deps, reverse_deps)


def _expand_graph(
    seed_files: set[Path],
    forward_deps: dict[Path, dict[Path, set[str]]],
    reverse_deps: dict[Path, dict[Path, set[str]]],
    *,
    include_blast_radius: bool,
) -> set[Path]:
    resolved = set(seed_files)
    queue = deque(f for f in seed_files if f.suffix == '.py')
    visited_deps = set(queue)
    while queue:
        curr = queue.popleft()
        for dep in forward_deps.get(curr, {}):
            if dep not in visited_deps:
                visited_deps.add(dep)
                resolved.add(dep)
                queue.append(dep)
    if include_blast_radius:
        queue = deque(f for f in seed_files if f.suffix == '.py')
        visited_impacts = set(queue)
        while queue:
            curr = queue.popleft()
            for dep in reverse_deps.get(curr, {}):
                if dep not in visited_impacts:
                    visited_impacts.add(dep)
                    resolved.add(dep)
                    queue.append(dep)
    return resolved


def resolve_section_files_via_graph(
    query: str,
    root_dir: Path,
    all_files: list[Path],
    signatures: dict[Path, dict],
    forward_deps: dict[Path, dict[Path, set[str]]],
    reverse_deps: dict[Path, dict[Path, set[str]]],
    *,
    include_blast_radius: bool = True,
) -> set[Path]:
    query_lower = query.lower()
    seed_files: set[Path] = set()
    for p in all_files:
        rel_str = p.relative_to(root_dir).as_posix().lower()
        if query_lower in rel_str:
            seed_files.add(p)
            continue
        if p.suffix == '.py':
            sig = signatures.get(p, {})
            if any(query_lower in cls['name'].lower() for cls in sig.get('classes', [])):
                seed_files.add(p)
            elif any(query_lower in fn['name'].lower() for fn in sig.get('functions', [])):
                seed_files.add(p)
            elif any(query_lower in const.lower() for const in sig.get('constants', [])):
                seed_files.add(p)
    if not seed_files:
        raise ExportError(f'No files or defined symbols matched query: {query!r}')
    return _expand_graph(seed_files, forward_deps, reverse_deps, include_blast_radius=include_blast_radius)


def trace_entry_files(
    entry: Path,
    root_dir: Path,
    all_files: list[Path],
    forward_deps: dict[Path, dict[Path, set[str]]],
    reverse_deps: dict[Path, dict[Path, set[str]]],
    *,
    include_blast_radius: bool = False,
) -> set[Path]:
    candidate = entry if entry.is_absolute() else root_dir / entry
    resolved_entry = candidate.resolve()
    if not resolved_entry.is_file():
        raise FileNotFoundError(f'Entrypoint file not found: {resolved_entry}')
    if resolved_entry not in set(all_files):
        raise ExportError(f'Entrypoint {resolved_entry} is outside valid project files.')
    return _expand_graph({resolved_entry}, forward_deps, reverse_deps, include_blast_radius=include_blast_radius)


def render_compact_markdown(
    files_to_export: list[Path],
    root_dir: Path,
    signatures: dict,
    forward_deps: dict,
    reverse_deps: dict,
    *,
    label: str | None = None,
) -> str:
    tag = f' ({label})' if label else ''
    lines = [
        f'# Codebase Linkage & Blast Radius Graph{tag}',
        '> Format: `[File]` -> **def** (symbols defined) | **imports** | **impacts** (files affected if this file changes)',
        '',
    ]
    for path in sorted(files_to_export):
        if path.suffix != '.py' or path.name == '__init__.py':
            continue
        rel_path = path.relative_to(root_dir).as_posix()
        sig = signatures.get(path, {})
        f_deps = forward_deps.get(path, {})
        r_deps = reverse_deps.get(path, {})
        consts = sig.get('constants', [])
        funcs = sig.get('functions', [])
        classes = sig.get('classes', [])
        if not (consts or funcs or classes or f_deps or r_deps):
            continue
        lines.append(f'### `{rel_path}`')
        if consts or funcs or classes:
            if funcs and not classes and not consts:
                fn_strs = [f"`{fn['name']}({fn['args']})`" for fn in funcs]
                lines.append(f"- **def**: {', '.join(fn_strs)}")
            else:
                lines.append('- **def**:')
                if consts:
                    lines.append(f"  - `const`: {', '.join(consts)}")
                if funcs:
                    fn_strs = [f"`{fn['name']}({fn['args']})`" for fn in funcs]
                    lines.append(f"  - `fn`: {', '.join(fn_strs)}")
                for cls in classes:
                    bases_str = f"({cls['bases']})" if cls['bases'] else ''
                    if cls['methods']:
                        method_strs = [f"{m['name']}({m['args']})" for m in cls['methods']]
                        lines.append(f"  - `class {cls['name']}{bases_str}`: {', '.join(method_strs)}")
                    else:
                        lines.append(f"  - `class {cls['name']}{bases_str}`")
        if f_deps:
            lines.append('- **imports**:')
            for target_path, syms in sorted(f_deps.items(), key=lambda x: str(x[0])):
                target_rel = target_path.relative_to(root_dir).as_posix()
                sym_list = sorted(syms)
                sym_str = '[*]' if sym_list == ['*'] else f"[{', '.join(sym_list)}]"
                lines.append(f'  - `{target_rel}`: `{sym_str}`')
        if r_deps:
            lines.append('- **impacts ->**')
            for dep_path, syms in sorted(r_deps.items(), key=lambda x: str(x[0])):
                dep_rel = dep_path.relative_to(root_dir).as_posix()
                sym_list = sorted(syms)
                sym_str = '[*]' if sym_list == ['*'] else f"[{', '.join(sym_list)}]"
                lines.append(f'  - `{dep_rel}`: `{sym_str}`')
        lines.append('')
    return '\n'.join(lines).rstrip() + '\n'


def render_compact_json(
    files_to_export: list[Path],
    root_dir: Path,
    signatures: dict,
    forward_deps: dict,
    reverse_deps: dict,
) -> str:
    modules_dict = {}
    for path in sorted(files_to_export):
        if path.suffix != '.py' or path.name == '__init__.py':
            continue
        rel_path = path.relative_to(root_dir).as_posix()
        sig = signatures.get(path, {})
        f_deps = {
            k.relative_to(root_dir).as_posix(): sorted(v)
            for k, v in forward_deps.get(path, {}).items()
            if k.name != '__init__.py'
        }
        r_deps = {
            k.relative_to(root_dir).as_posix(): sorted(v)
            for k, v in reverse_deps.get(path, {}).items()
            if k.name != '__init__.py'
        }
        if not sig.get('constants') and not sig.get('functions') and not sig.get('classes') and not f_deps and not r_deps:
            continue
        modules_dict[rel_path] = {'def': sig, 'imports': f_deps, 'impacts': r_deps}
    return json.dumps({'modules': modules_dict}, indent=2)


class DocstringStripper(ast.NodeTransformer):
    def _strip_docstring(self, node):
        if (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body.pop(0)
            if not node.body:
                node.body.append(ast.Pass())
        return self.generic_visit(node)

    def visit_Module(self, node):
        return self._strip_docstring(node)

    def visit_ClassDef(self, node):
        return self._strip_docstring(node)

    def visit_FunctionDef(self, node):
        return self._strip_docstring(node)

    def visit_AsyncFunctionDef(self, node):
        return self._strip_docstring(node)


def compress_whitespace(code: str) -> str:
    lines = [line.rstrip() for line in code.splitlines()]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    cleaned: list[str] = []
    empty_count = 0
    for line in lines:
        if not line:
            empty_count += 1
            if empty_count <= 1:
                cleaned.append(line)
        else:
            empty_count = 0
            cleaned.append(line)
    return '\n'.join(cleaned)


def clean_python_code(code: str, strip_comments: bool = True) -> str:
    if not strip_comments:
        return compress_whitespace(code)
    try:
        tree = ast.parse(code)
        transformed = DocstringStripper().visit(tree)
        ast.fix_missing_locations(transformed)
        return ast.unparse(transformed)
    except Exception:
        return compress_whitespace(code)


def build_filtered_tree(files: list[Path], root_dir: Path) -> str:
    tree_dict: dict = {}
    for f in sorted(files):
        rel = f.relative_to(root_dir)
        curr = tree_dict
        for part in rel.parts:
            curr = curr.setdefault(part, {})
    lines = ['.']

    def _render(d: dict, prefix: str = '') -> None:
        keys = sorted(d.keys())
        for idx, key in enumerate(keys):
            is_last = idx == len(keys) - 1
            connector = '└── ' if is_last else '├── '
            lines.append(f'{prefix}{connector}{key}')
            if d[key]:
                sub_prefix = prefix + ('    ' if is_last else '│   ')
                _render(d[key], sub_prefix)

    _render(tree_dict)
    return '\n'.join(lines)


def export_codebase(
    *,
    section: str | None = None,
    dir: Path | None = None,
    entry: Path | None = None,
    compact: bool = False,
    full: bool = False,
    format: Literal['xml', 'markdown', 'json'] | None = None,
    output: Path | None = None,
    strip_comments: bool = True,
    tree: bool = True,
    blast_radius: bool = True,
    include_tests: bool = False,
    root: Path | None = None,
) -> tuple[Path, int]:
    root_dir = Path(root).resolve() if root is not None else find_project_root()
    all_valid_files = get_all_valid_files(root_dir, include_tests=include_tests)
    all_py_files = [f for f in all_valid_files if f.suffix == '.py']
    signatures, forward_deps, reverse_deps = build_linkage_graph(root_dir, all_py_files)

    selected_format = format or ('markdown' if compact and not full else 'xml')
    ext_map = {'markdown': 'md', 'json': 'json', 'xml': 'xml'}
    ext = ext_map[selected_format]
    label: str | None = None

    if entry is not None:
        selected = trace_entry_files(
            entry, root_dir, all_valid_files, forward_deps, reverse_deps, include_blast_radius=blast_radius
        )
        files_to_export = sorted(selected)
        tag = re.sub('[^a-zA-Z0-9_-]', '_', entry.stem)
        label = f'Entry: {entry}'
        prefix = 'codebase_linkage' if compact and not full else 'codebase_full' if full else 'codebase'
        default_out_name = f'{prefix}_{tag}.{ext}'
    elif section is not None:
        selected = resolve_section_files_via_graph(
            section,
            root_dir,
            all_valid_files,
            signatures,
            forward_deps,
            reverse_deps,
            include_blast_radius=blast_radius,
        )
        files_to_export = sorted(selected)
        tag = re.sub('[^a-zA-Z0-9_-]', '_', section)
        label = f'Section: {section}'
        prefix = 'codebase_linkage' if compact and not full else 'codebase_full' if full else 'codebase'
        default_out_name = f'{prefix}_{tag}.{ext}'
    elif dir is not None:
        target_dir = (dir if dir.is_absolute() else root_dir / dir).resolve()
        if not target_dir.is_dir():
            raise NotADirectoryError(f'Directory does not exist: {target_dir}')
        files_to_export = [f for f in all_valid_files if f.resolve().is_relative_to(target_dir)]
        if not files_to_export:
            raise ExportError(f'No valid files found in {dir}.')
        tag = re.sub('[^a-zA-Z0-9_-]', '_', str(dir).strip('/\\'))
        label = f'Dir: {dir}'
        prefix = 'codebase_linkage' if compact and not full else 'codebase_full' if full else 'codebase'
        default_out_name = f'{prefix}_{tag}.{ext}'
    else:
        files_to_export = all_valid_files
        prefix = 'codebase_linkage' if compact and not full else 'codebase_full' if full else 'codebase'
        default_out_name = f'{prefix}.{ext}'

    output_path = Path(output) if output is not None else root_dir / default_out_name
    resolved_output = output_path.resolve()
    files_to_export = [f for f in files_to_export if f.resolve() != resolved_output]

    if compact and not full:
        if selected_format == 'json':
            content = render_compact_json(files_to_export, root_dir, signatures, forward_deps, reverse_deps)
        elif selected_format == 'xml':
            overview = render_compact_markdown(
                files_to_export, root_dir, signatures, forward_deps, reverse_deps, label=label
            )
            content = f'<codebase>\n  <linkage_overview>\n{overview}\n  </linkage_overview>\n</codebase>\n'
        else:
            content = render_compact_markdown(
                files_to_export, root_dir, signatures, forward_deps, reverse_deps, label=label
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding='utf-8')
        return (output_path, len(files_to_export))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if selected_format == 'json':
        files_payload = {}
        for path in files_to_export:
            rel_path = path.relative_to(root_dir).as_posix()
            raw_code = path.read_text(encoding='utf-8')
            files_payload[rel_path] = (
                clean_python_code(raw_code, strip_comments=strip_comments)
                if path.suffix == '.py'
                else compress_whitespace(raw_code)
            )
        payload: dict[str, object] = {}
        if full:
            payload['linkage'] = json.loads(
                render_compact_json(files_to_export, root_dir, signatures, forward_deps, reverse_deps)
            )['modules']
        if tree:
            payload['tree'] = build_filtered_tree(files_to_export, root_dir)
        payload['files'] = files_payload
        output_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
        return (output_path, len(files_to_export))

    with output_path.open('w', encoding='utf-8') as out:
        if selected_format == 'xml':
            out.write('<codebase>\n')
            if full:
                out.write('  <linkage_overview>\n')
                out.write(
                    render_compact_markdown(
                        files_to_export, root_dir, signatures, forward_deps, reverse_deps, label=label
                    )
                )
                out.write('\n  </linkage_overview>\n\n')
            if tree:
                out.write('  <file_tree>\n')
                out.write(build_filtered_tree(files_to_export, root_dir))
                out.write('\n  </file_tree>\n\n')
            out.write('  <files>\n')
            for path in files_to_export:
                rel_path = path.relative_to(root_dir).as_posix()
                try:
                    raw_code = path.read_text(encoding='utf-8')
                    content = (
                        clean_python_code(raw_code, strip_comments=strip_comments)
                        if path.suffix == '.py'
                        else compress_whitespace(raw_code)
                    )
                except Exception as exc:
                    content = f'Error reading file: {exc}'
                out.write(f'    <file path="{rel_path}">\n')
                out.write(content)
                out.write('\n    </file>\n')
            out.write('  </files>\n</codebase>\n')
        else:
            if full:
                out.write(
                    render_compact_markdown(
                        files_to_export, root_dir, signatures, forward_deps, reverse_deps, label=label
                    )
                )
                out.write('\n---\n\n')
            header_tag = f' ({label})' if label else ''
            out.write(f'# Implementation Source Files{header_tag}\n\n')
            if tree:
                out.write('## Structure\n```text\n')
                out.write(build_filtered_tree(files_to_export, root_dir))
                out.write('\n```\n\n')
            out.write('## Files\n\n')
            for path in files_to_export:
                rel_path = path.relative_to(root_dir).as_posix()
                lang = path.suffix.lstrip('.')
                if lang == 'sh':
                    lang = 'bash'
                elif lang == 'yml':
                    lang = 'yaml'
                try:
                    raw_code = path.read_text(encoding='utf-8')
                    content = (
                        clean_python_code(raw_code, strip_comments=strip_comments)
                        if path.suffix == '.py'
                        else compress_whitespace(raw_code)
                    )
                except Exception as exc:
                    content = f'Error reading file: {exc}'
                fence = '````' if '```' in content else '```'
                out.write(f'### `{rel_path}`\n{fence}{lang}\n{content}\n{fence}\n\n')
    return (output_path, len(files_to_export))


def export(
    section: Annotated[str | None, 'Query matching file path, class, function, or constant'] = None,
    dir: Annotated[Path | None, 'Export only files inside this subdirectory'] = None,
    entry: Annotated[Path | None, 'Trace transitive imports starting from an entrypoint .py file'] = None,
    compact: Annotated[bool, 'Export only the linkage & signature graph without source code'] = False,
    full: Annotated[bool, 'Include linkage overview at the top followed by full source code'] = False,
    format: Annotated[Literal['xml', 'markdown', 'json'] | None, 'Output format (default: xml for code, markdown for --compact)'] = None,
    output: Annotated[Path | None, 'Output file path'] = None,
    strip_comments: Annotated[bool, 'Strip comments and docstrings from Python files'] = True,
    tree: Annotated[bool, 'Include directory tree structure'] = True,
    blast_radius: Annotated[bool, 'Include downstream files impacted by --section or --entry'] = True,
    include_tests: Annotated[bool, 'Include tests/ directory'] = False,
    root: Annotated[Path | None, 'Override detected project root'] = None,
) -> None:
    out_path, count = export_codebase(
        section=section,
        dir=dir,
        entry=entry,
        compact=compact,
        full=full,
        format=format,
        output=output,
        strip_comments=strip_comments,
        tree=tree,
        blast_radius=blast_radius,
        include_tests=include_tests,
        root=root,
    )
    mode = 'compact linkage graph' if compact and not full else 'hybrid' if full else 'full'
    print(f'Exported {mode} context ({count} files) -> {out_path}')


def cli() -> None:
    auto_cli(export, prog='gdr-export')


if __name__ == '__main__':
    cli()