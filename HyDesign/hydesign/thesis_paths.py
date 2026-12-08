"""Portable paths for thesis outputs; code and weather paths stay in HyDesign.

Default: the results/ sibling of the HyDesign checkout. On HPC, optionally set
HYDESIGN_RESULTS_DIR to a scratch/project directory before starting Python.
Run-local CSVs, dispatches, figures and logs stay together for reproducibility.
"""
import os
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]


def results_root():
    configured = os.environ.get('HYDESIGN_RESULTS_DIR')
    return Path(configured).expanduser().resolve() if configured else CODE_ROOT.parent / 'results'


def results_path(relative='optimization/hpp_sizing_runs'):
    """Build a results path, creating its parent directories on demand."""
    path = results_root() / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _legacy_tail(value):
    parts = str(value).replace('\\', '/').split('/')
    for name, category in (('hpp_sizing_runs','optimization'),
                           ('joint_hpp_dc_sizing_runs','optimization'),
                           ('benchmarks','sensitivity')):
        if name in parts:
            return category, Path(*parts[parts.index(name):])
    return None


def output_directory(value=None):
    """Resolve relative output overrides against results/, not the process cwd.

    Redirect legacy repository output paths. Explicit external absolute paths
    remain supported for cluster scratch storage and test temporary directories.
    """
    if value is None:
        return results_path()
    path = Path(value).expanduser()
    # Do not relocate an explicit path already inside the configured results root.
    if path.is_absolute() and path.resolve().is_relative_to(results_root()):
        return path
    legacy = _legacy_tail(value)
    # Explicit temporary/external directories may contain a conventional run
    # folder name. Only redirect repository, workspace and relative old paths.
    normalized = str(value).replace('\\', '/').removeprefix('//?/')
    in_workspace = any(normalized.startswith(str(p).replace('\\','/') + '/')
                       for p in (CODE_ROOT, CODE_ROOT.parent))
    foreign_repository = '/HyDesign/' in normalized
    if legacy and (not path.is_absolute() or in_workspace or foreign_repository):
        category, tail = legacy
        return results_path(str(Path(category) / tail))
    if not path.is_absolute():
        return results_path(str(path))
    return path


def resolve_result_path(value, base=None):
    """Find saved data after moving complete run folders; never rewrite archives.

    Accept old Windows paths on Linux and old paths from another checkout.
    Prefer a supplied relocated run/batch directory when resolving its metadata.
    Then try the new layout, a directly moved results/<old-folder>, the outer
    project folder, and finally the original location.
    """
    text = str(value).replace('\\', '/').removeprefix('//?/')
    parts = text.split('/')
    original = Path(value).expanduser()
    candidates = []
    if base is not None:
        base = Path(base)
        for anchor in (base, *list(base.parents)[:3]):
            if anchor.name in parts:
                index = len(parts) - 1 - parts[::-1].index(anchor.name)
                candidates.append(anchor.joinpath(*parts[index+1:]))
        if not original.is_absolute() and ':' not in text:
            candidates.append(base / text)
    legacy = _legacy_tail(value)
    if legacy:
        category, tail = legacy
        candidates += [results_root()/category/tail, results_root()/tail,
                       CODE_ROOT.parent/tail, CODE_ROOT/tail]
        if category == 'sensitivity': candidates.append(CODE_ROOT/'docs'/tail)
    candidates.append(original)
    for path in candidates:
        if path.exists(): return path
    return original


def _output_path(path):
    """Allow nested experiment checkpoints beyond Windows' legacy 260-character limit."""
    path = resolve_result_path(path).resolve()
    value = str(path)
    if os.name == "nt" and len(value) > 180 and not value.startswith("\\\\?\\"):
        value = "\\\\?\\UNC\\" + value[2:] if value.startswith("\\\\") else "\\\\?\\" + value
    return Path(value)
