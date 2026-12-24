"""Differences between two cases, entry by entry (formatting and comments do not count)."""

from __future__ import annotations

import difflib
import math
import re
from pathlib import Path

from . import dictparse, fields

_MAX_BYTES = 2_000_000
_SKIP_DIRS = {"polyMesh", "triSurface", "geometry", "extendedFeatureEdgeMesh"}
_NOT_DICTS = (".stl", ".obj", ".gz", ".eMesh", ".vtk", ".csv", ".dat", ".foam", ".msh")
_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|#\{.*?#\}|[][(){}/]|-(?=\$)|[^][(){}/\s"]+', re.S)
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _files(case: Path) -> dict[str, Path]:
    """The files that define a case. The initial fields appear under `0/` whether they live in 0 or 0.orig."""
    out: dict[str, Path] = {}
    for top in ("system", "constant"):
        for p in sorted((case / top).rglob("*")) if (case / top).is_dir() else []:
            rel = p.relative_to(case)
            if p.is_file() and not _SKIP_DIRS.intersection(rel.parts) and not p.name.endswith(_NOT_DICTS):
                out[rel.as_posix()] = p
    initial = next((d for n in ("0", "0.orig") if (d := case / n).is_dir()), None)
    if initial is None and (times := fields.time_dirs(case)):
        initial = case / times[0]
    if initial:
        for p in sorted(initial.rglob("*")):
            if p.is_file() and not p.name.endswith(_NOT_DICTS):
                out["0/" + p.relative_to(initial).as_posix()] = p
    for p in sorted(case.glob("All*")):
        if p.is_file():
            out[p.name] = p
    return out


def _flat(d: dict, prefix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in d.items():
        if not prefix and k == "FoamFile":
            continue
        k = re.sub(r"^\$\{([^{}]+)\}$", r"$\1", k)  # as every edit with openfoam.com's foamDictionary writes `${name};`
        if isinstance(v, dict) and v:
            out.update(_flat(v, f"{prefix}{k}/"))
        else:
            out[prefix + k] = "" if v is None else "{}" if isinstance(v, dict) else v
    return out


def _tokens(value: str) -> list[str]:
    """The parts of a value, with macros and #eval the way foamDictionary of openfoam.com writes them."""
    value = re.sub(r"#eval\s*#\{(.*?)#\}", r"#eval {\1}", value, flags=re.S)
    value = re.sub(r"\$\{([\w.:/^]+)\}(?!\w)", r"$\1", value)
    return _TOKEN.findall(re.sub(r"(\$[\w.:/^]+) ;(?= \})", r"\1", value))


def _same(x: str, y: str) -> bool:
    """Whether two values only differ in blanks and in how numbers are written: every edit with foamDictionary writes all
    numbers of a file again, 1e-3 as 0.001 for example, and with 15 digits."""
    if x == y:
        return True
    a, b = _tokens(x), _tokens(y)
    return len(a) == len(b) and all(
        p == q or bool(_NUMBER.fullmatch(p) and _NUMBER.fullmatch(q)) and math.isclose(float(p), float(q), rel_tol=1e-14)
        for p, q in zip(a, b, strict=True)
    )


def _short(v: str, n: int = 200) -> str:
    return v if len(v) <= n else v[: n - 3] + "..."


def _pair(old: str, new: str, n: int = 200) -> list[str]:
    """Both values; long ones cut to the same stretch around their first difference."""
    if max(len(old), len(new)) <= n:
        return [old, new]
    at = next((i for i, (x, y) in enumerate(zip(old, new, strict=False)) if x != y), min(len(old), len(new)))
    start = max(0, at - n // 4)
    return [("..." if start else "") + v[start : start + n] + ("..." if len(v) > start + n else "") for v in (old, new)]


def compare(a: Path, b: Path, max_entries: int = 60, readable=lambda p: True) -> dict:
    """What differs in case `a` relative to `b`: files only in one of them, and changed entries as [b, a]."""
    fa, fb = _files(a), _files(b)
    out: dict = {"only_in_case": sorted(fa.keys() - fb.keys()), "only_in_other": sorted(fb.keys() - fa.keys())}
    differ: dict[str, object] = {}
    same = 0
    for rel in sorted(fa.keys() & fb.keys()):
        pa, pb = fa[rel], fb[rel]
        if not (readable(pa) and readable(pb)):
            differ[rel] = "link to a file outside the allowed roots, not compared"
            continue
        if max(pa.stat().st_size, pb.stat().st_size) > _MAX_BYTES:
            if pa.stat().st_size != pb.stat().st_size or pa.read_bytes() != pb.read_bytes():
                differ[rel] = "differs (too large to compare entry by entry)"
            else:
                same += 1
            continue
        ta, tb = pa.read_text(errors="replace"), pb.read_text(errors="replace")
        if ta == tb:
            same += 1
            continue
        if rel.startswith("All"):
            lines = [ln for ln in difflib.unified_diff(tb.splitlines(), ta.splitlines(), "other", "case", lineterm="", n=0)][2:]
            differ[rel] = lines[:max_entries]
            continue
        da, db = _flat(dictparse.parse(ta)), _flat(dictparse.parse(tb))
        entry: dict = {}
        changed = {k: _pair(db[k], da[k]) for k in da.keys() & db.keys() if not _same(da[k], db[k])}
        added = {k: _short(da[k]) for k in da.keys() - db.keys()}
        removed = {k: _short(db[k]) for k in db.keys() - da.keys()}
        for name, part in (("changed", changed), ("added", added), ("removed", removed)):
            if part:
                keys = sorted(part)
                entry[name] = {k: part[k] for k in keys[:max_entries]}
                if len(keys) > max_entries:
                    entry[name]["..."] = f"{len(keys) - max_entries} more"
        if entry:
            differ[rel] = entry
        else:
            same += 1  # only comments or formatting
    out["different"] = differ
    out["identical_files"] = same
    return out
