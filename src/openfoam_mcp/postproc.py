"""Readers for function-object output under postProcessing/."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .errors import FoamError

_DATA_SUFFIXES = {".dat", ".xy", ".csv", ".raw", ""}


_TIME_PART = re.compile(r"^[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?$")
_SAME_AGE_S = 1.5  # files of a copied case can be this much out of order, and the clock of WSL steps back now and then


def _superseded_name(p: Path) -> str:
    """openfoam.com writes `0/coefficient_0.dat` when a run from time 0 finds a `coefficient.dat` there: the name without that.

    Only histories over time get such a copy; sampled sets named `line` and `line_0` are different tables."""
    name = p.stem.removesuffix(f"_{p.parent.name}") + p.suffix
    if name in ("", p.name) or not (p.is_file() and p.with_name(name).is_file()):
        return p.name
    return name if (header_columns(p) or [""])[0].lower() == "time" else p.name


def newest_version(p: Path) -> Path:
    """The most recent of a file and the copies that later runs from the same time wrote beside it."""
    if not p.is_file():
        return p
    return max((q for q in p.parent.glob(f"*{p.suffix}") if _superseded_name(q) == p.name), key=lambda q: q.stat().st_mtime, default=p)


def _just_after(start: str) -> float:
    """A start time given by the name of a directory, which may be rounded."""
    return float(start) + 5e-6 * abs(float(start))


def _last_time(path: Path) -> float:
    """The time in the last row of a history; -inf if there is none."""
    if (header_columns(path) or [""])[0].lower() != "time":
        return -math.inf
    with open(path, "rb") as f:
        f.seek(max(0, path.stat().st_size - 1_000_000))
        rows = [line.split(None, 1)[:1] for line in f.read().decode(errors="replace").splitlines()]
    return next((float(r[0]) for r in reversed(rows) if r and _is_number(r[0])), -math.inf)


def _by_age(files: dict[str, Path]) -> list[str]:
    """The start times of runs in the order in which they were made, by the time of a file that each of them wrote.

    An earlier start normally comes first; after a rerun it is the more recent one. Where one run ends before the other
    begins, they may be parts of the same run, and only a clear difference in age says otherwise."""

    def is_rerun(early: str, late: str) -> bool:
        gap = files[early].stat().st_mtime - files[late].stat().st_mtime
        return gap > _SAME_AGE_S or (gap > 0 and _last_time(files[early]) > _just_after(late))

    order: list[str] = []
    for t in sorted(files, key=float):
        at = len(order)
        while at and is_rerun(order[at - 1], t):
            at -= 1
        order.insert(at, t)
    return order


def _function_dirs(path: str) -> list[str]:
    """What names the function in `postProcessing/<function>/<time>/<file>`: its name, with that of a region before it or
    (probes of openfoam.com) after it."""
    first, *dirs = path.split("/")[1:-1] or path.split("/")[1:]
    return [first, *dirs[: next((i for i, x in enumerate(dirs) if _TIME_PART.match(x)), len(dirs))]]


def find_function(case_dir: Path, name: str, readable: Callable[[Path], bool] = Path.is_file) -> str:
    """The table that a function object wrote, by the function's name or `region/function`."""
    outputs = list_outputs(case_dir, 10_000, readable)
    mine = [g for g in outputs if name in ("/".join(dirs := _function_dirs(g["latest"])), *dirs)]
    tables = [g for g in mine if g.get("columns")]
    if len(tables) == 1:
        return tables[0].get("pattern") or tables[0]["latest"]
    if tables:
        raise FoamError(f"'{name}' wrote several tables; give the path of one: {', '.join(g.get('pattern') or g['latest'] for g in tables[:20])}")
    if mine:
        raise FoamError(f"'{name}' wrote no table with column names. Its files, to be read by path: {', '.join(g['latest'] for g in mine[:20])}")
    known = sorted({"/".join(_function_dirs(g["latest"])) for g in outputs})
    raise FoamError(f"No table of a function '{name}' under postProcessing/. Available: {', '.join(known) or 'none'}.")


def list_outputs(case_dir: Path, max_groups: int = 100, readable: Callable[[Path], bool] = Path.is_file) -> list[dict]:
    """Function-object outputs grouped across time directories.

    `postProcessing/<function>/<time>/<file>` repeated for many times becomes one entry with the
    list of times and the path of the one written last; tabular files report their columns.
    """
    root = case_dir / "postProcessing"
    if not root.is_dir():
        return []
    groups: dict[tuple[str, ...], dict] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or not readable(p):
            continue
        parts = p.relative_to(root).parts
        times = [x for x in parts[:-1] if _TIME_PART.match(x)]
        parts = (*parts[:-1], _superseded_name(p))
        key = tuple("<time>" if _TIME_PART.match(x) else x for x in parts)
        g = groups.setdefault(key, {"pattern": "postProcessing/" + "/".join(key), "times": [], "files": []})
        g["times"].append(times[0] if times else None)
        g["files"].append(p)
    out = []
    for g in list(groups.values())[:max_groups]:
        order = sorted(range(len(g["files"])), key=lambda i: g["files"][i].stat().st_mtime)
        ts = sorted({t for t in g["times"] if t is not None}, key=float)
        newest = {g["times"][i]: i for i in order}
        # After a rerun the highest time may be left from an older run.
        latest = g["files"][newest[_by_age({t: g["files"][newest[t]] for t in ts})[-1]] if ts else order[-1]]
        entry: dict = {"latest": str(latest.relative_to(case_dir)), "bytes": latest.stat().st_size}
        older = [g["files"][i] for i in order if newest[g["times"][i]] != i]
        if older:
            entry["from_earlier_runs"] = [str(p.relative_to(case_dir)) for p in older[:10]]
        if len(ts) > 1:
            entry["pattern"] = g["pattern"]
            entry["times"] = ts if len(ts) <= 8 else [*ts[:3], "...", *ts[-3:]]
            entry["count"] = len(ts)
        if latest.suffix in _DATA_SUFFIXES and latest.stat().st_size < 200_000_000:
            cols = header_columns(latest)
            if cols:
                entry["columns"] = cols
        out.append(entry)
    return out


def header_columns(path: Path) -> list[str] | None:
    """Column names of a table, with vectors expanded into `name_x`, `name_y`, `name_z`; None without a header."""
    header, first = _head(path)
    return None if header is None else _names(header, first) or _names(header, None)


def _head(path: Path) -> tuple[str | None, str | None]:
    """The header line (the last comment, or a CSV's first line) and the first line of data."""
    header = None
    with open(path, errors="replace") as f:
        for i, line in enumerate(f):
            if line.startswith("#"):
                header = line[1:].rstrip()
            elif line.strip():
                if header is None and "," in line and not any(_is_number(x) for x in line.split(",")):
                    header = line.rstrip()  # `y,p,U_x,U_y,U_z`
                    continue
                return header, line
            if i > 200:
                break
    return header, None


_TOKEN = re.compile(r"[()]|[^\s(),]+(?:\([^()]*\))*")


def _items(line: str) -> list:
    """Split a data line into words and (nested) lists: `0 mag(U) ((1 2 3) (4 5 6))` -> ['0', 'mag(U)', [[...], [...]]]."""
    stack: list[list] = [[]]
    for tok in _TOKEN.findall(line):
        if tok == "(":
            stack.append([])
        elif tok == ")":
            if len(stack) > 1:
                done = stack.pop()
                stack[-1].append(done)
        else:
            stack[-1].append(tok)
    while len(stack) > 1:
        done = stack.pop()
        stack[-1].append(done)
    return stack[0]


def _flat(items: list) -> list[str]:
    out: list[str] = []
    for x in items:
        if isinstance(x, list):
            out.extend(_flat(x))
        else:
            out.append(x)
    return out


def _names(header: str, row: str | None) -> list[str] | None:
    """Split a header line. Names are separated by tabs or runs of blanks but may contain single blanks, except where
    openfoam.com writes `total_x total_y total_z` in one tab field: take whichever way fits the data, None if none does."""
    header = header.strip()
    if "," in header and "\t" not in header:
        options = [[c.strip() for c in header.split(",")]]
    else:
        options = [
            [c.strip() for c in header.split("\t") if c.strip()],
            [c.strip() for c in re.split(r"\t|\s{2,}", header) if c.strip()],
            header.split(),
        ]
    if row is None:
        return _unique(next((o for o in options[1:] if len(o) > 1), options[-1]))
    items = row.split(",") if len(options) == 1 and "," in row else _items(row)
    for names in options:
        if len(names) == len(items):
            return _unique([n for name, item in zip(names, items, strict=True) for n in _expand(name, item)])
        # `average(a) average(b) average(U)` above one vector does not name its components: a and b were not found.
        if len(names) == len(_flat(items)) and not any(re.fullmatch(r"\w+\(.+\)", n) for n in names):
            return _unique(names)
    return None


_SUFFIXES = {3: ["x", "y", "z"], 6: ["xx", "xy", "xz", "yy", "yz", "zz"], 9: ["xx", "xy", "xz", "yx", "yy", "yz", "zx", "zy", "zz"]}


def _expand(name: str, item) -> list[str]:
    """Names for the components of one column: `U` with a vector -> U_x, U_y, U_z; `forces(pressure viscous)` with two
    vectors -> forces_pressure_x, ..., forces_viscous_z."""
    if not isinstance(item, list):
        return [name]
    parts = [str(i) for i in range(len(item))]
    if any(isinstance(x, list) for x in item):
        if (m := re.fullmatch(r"(.*?)\(([^()]*)\)", name)) and len(m.group(2).split()) == len(item):
            name, parts = m.group(1), m.group(2).split()
    else:
        parts = _SUFFIXES.get(len(item), parts)
    return [n for part, x in zip(parts, item, strict=True) for n in _expand(f"{name}_{part}", x)]


def _unique(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        out.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    return out


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


_NO_VALUE = {"nan", "-nan", "n/a", ""}

Table = tuple[list[str], np.ndarray, dict[int, list[str]]]


def load_table(path: Path) -> Table:
    """Numeric table plus text columns (e.g. patch names), keyed by column index."""
    header, first = _head(path)
    names = _names(header, first) if header is not None else None
    rows: list[list[str]] = []
    lines: dict[int, str] = {}  # the first of each width
    csv = path.suffix == ".csv"
    with open(path, errors="replace") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            rows.append([x.strip() for x in line.split(",")] if csv else _flat(_items(line)) if "(" in line else line.replace(",", " ").split())
            lines.setdefault(len(rows[-1]), line)
    if rows and names and [x.strip() for x in rows[0]] == names:
        rows.pop(0)  # the header line of a CSV file
    if not rows:
        names = header_columns(path) or []
        return names, np.zeros((0, len(names) or 1)), {}
    # A line still being written is shorter than the rest; keep the rows that match the header, or else the majority.
    widths = Counter(map(len, rows))
    width = len(names) if names and len(names) in widths else widths.most_common(1)[0][0]
    rows = [r for r in rows if len(r) == width]
    labels: dict[int, list[str]] = {}
    columns = []
    for i, col in enumerate(zip(*rows, strict=True)):
        try:
            columns.append(np.array(col, dtype=float))
        except ValueError:
            values = [float(x) if _is_number(x) else math.nan for x in col]
            columns.append(np.array(values))
            if any(math.isnan(v) and x.lower() not in _NO_VALUE for v, x in zip(values, col, strict=True)):
                labels[i] = list(col)
    if not names or len(names) != width:
        names = header and _names(header, lines[width])
    if not names:
        names, items = _names(header, None) if header else [], lines[width].split(",") if csv else _items(lines[width])
        if len(names) > len(items):  # nobody can tell which ones apply
            names = names[:1] + [n for i, item in enumerate(items[1:], 1) for n in _expand(f"col{i}", item)]
        names += [f"col{i}" for i in range(len(names), width)]
    return names, np.column_stack(columns), labels


def names_note(path: Path, table: Table) -> str | None:
    """Why the columns of a table do not have the names of its header."""
    header = header_columns(path) or []
    if not table[1].size or len(header) < 2 or any(n.startswith(header[1]) for n in table[0]):
        return None
    return (
        f"The header of {path.name} names {len(header)} columns ({', '.join(header[:12])}{', ...' if len(header) > 12 else ''}), but the rows "
        "hold fewer values, usually because a field was not found (see the warnings in the solver log). Here they are called col1, col2, ..."
    )


def merge_restarts(case_dir: Path, pattern: str, readable: Callable[[Path], bool] = Path.is_file) -> tuple[Table, list[str], str | None]:
    """One continuous history from `postProcessing/<function>/<time>/<file>`: every (re)start of a run opens a new
    directory. A piece replaces what earlier runs wrote for the times after its start, as a rerun does with the results
    themselves. Returns the table, the start times of the pieces in it, and a note on what a newer run replaced."""
    head, _, rest = pattern.partition("<time>")
    base = case_dir / head
    found = [p for p in base.iterdir() if p.is_dir() and _TIME_PART.match(p.name) and (p / rest.lstrip("/")).is_file()] if base.is_dir() else []
    if not found:
        raise FoamError(f"Nothing matches {pattern}.")
    files = {p.name: newest_version(p / rest.lstrip("/")) for p in sorted(found, key=lambda p: float(p.name))}
    if hidden := next((p for p in files.values() if not readable(p)), None):
        raise FoamError(f"'{hidden.relative_to(case_dir)}' is outside the case directory (a link leads there).")
    everything = {t: load_table(f) for t, f in files.items()}
    tables = {t: tab for t, tab in everything.items() if tab[1].shape[0]} or dict([everything.popitem()])
    if len(tables) > 1 and (profile := next((tab[0][0] for tab in tables.values() if tab[0][0].lower() != "time"), None)):
        raise FoamError(f"These files are separate profiles against '{profile}', not one history over time; read one of them, e.g. time {[*tables][-1]}.")
    order = _by_age(files)
    pieces, replaced, by, begun, seconds = [], [], {}, {}, math.inf
    for start, (names, arr, texts) in tables.items():
        newer = order[order.index(start) + 1 :]
        cuts = [t for t in newer if t in tables]
        after, again = min(map(_just_after, cuts), default=math.inf), min((tables[t][1][0, 0] for t in cuts), default=math.inf)
        keep = ~((arr[:, 0] > after) | (arr[:, 0] >= again))
        if keep.any() or len(tables) == 1:
            pieces.append((start, (names, arr[keep], {i: [x for x, ok in zip(col, keep, strict=True) if ok] for i, col in texts.items()})))
        # A continued run may repeat the time it starts from; anything beyond that is worth telling.
        lost = arr[~keep, 0]
        if lost.size and (not keep.any() or ((lost > after) & (lost != again)).any()):
            replaced.append(f"{lost.size} rows of {start}/ (t = {lost[0]:g} to {lost[-1]:g})")
            by |= dict.fromkeys(cuts)
            seconds = min(seconds, *(abs(files[t].stat().st_mtime - files[start].stat().st_mtime) for t in cuts))
        begun |= dict.fromkeys(t for t in newer if t not in tables and (arr[keep, 0] > _just_after(t)).any())
    names = pieces[0][1][0]
    if any(tab[0] != names for _, tab in pieces):
        raise FoamError("The columns differ between the time directories; read the files one by one.")
    labels = {i: [x for _, (_, arr, texts) in pieces for x in texts.get(i, [""] * arr.shape[0])] for _, tab in pieces for i in tab[2]}
    notes = []
    if replaced:
        notes.append(
            f"Left out as outdated: {', '.join(replaced)}. By the file times, a run from {' or '.join(sorted(by, key=float))} was written later"
            f"{' (only seconds apart, so this is not certain)' if seconds < 5 else ''}. File times can be wrong in a copied case: "
            "then read the files one by one by their paths."
        )
    for (early, _), (late, _) in zip(pieces, pieces[1:], strict=False):
        if (gap := files[early].stat().st_mtime - files[late].stat().st_mtime) > 0.1:  # enough for a small case to run
            notes.append(
                f"{early}/ was written {gap:.1f} s after {late}/. If that was a rerun, and not the order of copying or a clock that was set back, "
                f"the rows after {late} belong to an earlier run."
            )
            break
    for t in begun:
        notes.append(f"A newer run from {t} has written no row of this table yet: the rows after {t} belong to an earlier run.")
    notes += list(dict.fromkeys(n for start, tab in pieces if (n := names_note(files[start], tab))))
    return (names, np.concatenate([tab[1] for _, tab in pieces]), labels), [start for start, _ in pieces], " ".join(notes) or None


def probe_locations(path: Path) -> dict[str, list[float]]:
    """Where the columns of a probes file were sampled: `# Probe 0 (0.05 0.05 0.005)`."""
    out = {}
    with open(path, errors="replace") as f:
        for line in f:
            if not line.startswith("#"):
                break
            if m := re.match(r"#\s*Probe\s+(\d+)\s+\(([^)]*)\)", line):
                out[m.group(1)] = [float(x) for x in m.group(2).split() if _is_number(x)]
    return out


def _clean(v: float):
    v = float(v)
    return v if math.isfinite(v) else None


def select(table: Table, where: dict[str, str]) -> Table:
    """The rows whose text columns have the given values, e.g. {'patch': 'lowerWall'}."""
    names, arr, labels = table
    keep = np.ones(arr.shape[0], dtype=bool)
    for name, wanted in where.items():
        i = names.index(name) if name in names else None
        if i not in labels:
            raise FoamError(f"'{name}' is not a text column. Text columns: {[names[k] for k in labels] or 'none'}.")
        keep &= np.array([x == wanted for x in labels[i]], dtype=bool)
        if not keep.any():
            raise FoamError(f"No row has {name}={wanted}. Values: {sorted(set(labels[i]))[:30]}.")
    return names, arr[keep], {i: [x for x, ok in zip(col, keep, strict=True) if ok] for i, col in labels.items()}


def group_column(table: Table) -> int | None:
    """The text column that tells apart the rows written at one time (one per patch, or per field), if there is one."""
    _, arr, labels = table
    if arr.shape[0] < 2 or np.unique(arr[:, 0]).size == arr.shape[0]:
        return None
    for i, col in labels.items():
        if 1 < len(set(col)) <= 50 and len({*zip(arr[:, 0], col, strict=True)}) == arr.shape[0]:
            return i
    return None


def _column_stats(names: list[str], arr: np.ndarray, idx: list[int], labels: dict[int, list[str]]) -> dict:
    stats = {}
    tail_n = max(1, arr.shape[0] // 10)
    for i in idx[1:] if len(idx) > 1 else idx:
        if i in labels:
            continue
        col = arr[:, i]
        finite = col[np.isfinite(col)]
        if finite.size == 0:
            continue
        recent = col[-tail_n:][np.isfinite(col[-tail_n:])]
        stats[names[i]] = {
            "last": _clean(col[-1]),
            "min": _clean(finite.min()),
            "max": _clean(finite.max()),
            "mean": _clean(finite.mean()),
            "mean_last_10pct": _clean(recent.mean()) if recent.size else None,
            "std_last_10pct": _clean(recent.std()) if recent.size else None,
        }
    return stats


def summarize_table(
    names: list[str], arr: np.ndarray, columns: list[str] | None, max_rows: int, labels: dict[int, list[str]] | None = None
) -> dict:
    labels = labels or {}
    group = group_column((names, arr, labels))
    if columns:
        missing = [c for c in columns if c not in names]
        if missing:
            raise KeyError(f"Unknown columns {missing}; available: {names}")
        idx = [0] + [names.index(c) for c in columns if names.index(c) != 0]
        if group is not None and group not in idx:
            idx.insert(1, group)
    else:
        idx = list(range(len(names)))
    sel_names = [names[i] for i in idx]
    out: dict = {"columns": sel_names, "rows_total": int(arr.shape[0])}
    if arr.shape[0] == 0:
        return out
    if group is None:
        out["stats"] = _column_stats(names, arr, idx, labels)
    else:
        out["stats_by"] = names[group]
        out["stats"] = {}
        for value in dict.fromkeys(labels[group]):
            rows = np.array([x == value for x in labels[group]])
            out["stats"][value] = _column_stats(names, arr[rows], idx, labels)
    if max_rows > 0:
        # Sample whole time levels, so that every patch or field shows up.
        keys = list(dict.fromkeys(arr[:, 0].tolist())) if group is not None else list(range(arr.shape[0]))
        per_key = arr.shape[0] / len(keys)
        step = max(1, math.ceil(len(keys) * per_key / max_rows))
        chosen = keys[::step]
        if chosen[-1] != keys[-1]:
            chosen.append(keys[-1])
        wanted = set(chosen)
        picks = [r for r in range(arr.shape[0]) if arr[r, 0] in wanted] if group is not None else chosen
        out["rows"] = [[labels[i][r] if i in labels else _clean(arr[r, i]) for i in idx] for r in picks]
        if step > 1:
            out["rows_note"] = f"every {step}th {'time' if group is not None else 'row'} shown (plus the last)"
    return out
