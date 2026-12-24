"""Path resolution with sandboxing to the configured roots."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

from .errors import FoamError

if TYPE_CHECKING:
    from .config import Settings

_WIN_PATH = re.compile(r"^([A-Za-z]):[\\/](.*)$")
# How Windows programs see files inside WSL: \\wsl.localhost\Ubuntu\home\me or \\wsl$\Ubuntu\home\me.
_WSL_UNC = re.compile(r"^[\\/]{2}wsl(?:\$|\.localhost)[\\/][^\\/]+(?:[\\/](.*))?$", re.I)


def from_windows(path: str) -> str:
    """Translate `C:\\foo\\bar` to `/mnt/c/foo/bar` (and `\\\\wsl.localhost\\<distro>\\home` to `/home`) so
    Windows-side clients can pass native paths."""
    if m := _WSL_UNC.match(path.strip()):
        return "/" + (m.group(1) or "").replace("\\", "/")
    m = _WIN_PATH.match(path.strip())
    if not m:
        return path
    return f"/mnt/{m.group(1).lower()}/" + m.group(2).replace("\\", "/")


def within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _as_on_disk(path: Path, root: Path) -> Path:
    """The path below `root` in the spelling of the disk. Many disks ignore case (macOS, Windows drives in WSL), so that
    'Wing' is the case 'wing', while cases and the jobs in them are told apart by their paths."""
    out = root
    for part in path.relative_to(root).parts:
        try:
            names = os.listdir(out)
            if part not in names:
                wanted = os.lstat(out / part)
                part = next((n for n in names if os.path.samestat(os.lstat(out / n), wanted)), part)
        except OSError:
            pass  # it does not exist yet
        out /= part
    return out


def resolve_case(settings: Settings, case: str, must_exist: bool = True) -> Path:
    """Resolve a case name (relative to the workspace) or an absolute path inside an allowed root."""
    if not case or not case.strip():
        raise FoamError("A case name or path is required.")
    raw = Path(from_windows(case)).expanduser()
    path = (raw if raw.is_absolute() else settings.workspace / raw).resolve()
    root = next((r for r in settings.roots if within(path, r)), None)
    if root is None:
        roots = ", ".join(str(r) for r in settings.roots)
        raise FoamError(f"{path} is outside the allowed roots ({roots}). Start the server with --root to allow it.")
    path = _as_on_disk(path, root)
    workspace = settings.workspace.resolve()
    if path == workspace or within(workspace, path):
        raise FoamError("The case must be a directory inside the workspace, not the workspace itself.")
    if within(path, settings.state_dir.resolve()):
        raise FoamError(f"{path} holds the server's own job records, not a case.")
    if must_exist:
        if not path.is_dir():
            raise FoamError(f"Case not found: {path}. Use list_cases or create_case.")
        if not (path / "system").is_dir() and not (path / "gpu.json").is_file():
            raise FoamError(f"{path} is not an OpenFOAM case (no system/ directory) or a GPU case.")
    return path


def case_file(case_dir: Path, rel: str) -> Path:
    """Resolve a path relative to a case, refusing anything that escapes it."""
    p = Path(from_windows(rel))
    if p.is_absolute():
        target = p.resolve()
    else:
        target = (case_dir / p).resolve()
    if not within(target, case_dir.resolve()):
        link = "" if p.is_absolute() or ".." in p.parts else " (a link leads there)"
        raise FoamError(f"'{rel}' is outside the case directory{link}.")
    return target


def new_case_name(path: Path) -> None:
    """Refuse directories OpenFOAM cannot work in: it strips these characters from file names and then fails."""
    if m := re.search(r"[\s\"'$;{}]", str(path)):
        raise FoamError(f"OpenFOAM cannot handle {m.group(0)!r} in a path ({path}); use letters, digits, '_', '-', '.' and '+'.")


def display(case_dir: Path, settings: Settings) -> str:
    """Short name for a case: relative to the workspace when possible."""
    ws = settings.workspace.resolve()
    return str(case_dir.relative_to(ws)) if within(case_dir, ws) else str(case_dir)
