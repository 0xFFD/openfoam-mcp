"""Field file statistics without ParaView (ASCII and binary field files, reconstructed or decomposed)."""

from __future__ import annotations

import gzip
import math
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import dictparse

_NUM_TIME = re.compile(r"^[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?$")


def time_dirs(case_dir: Path) -> list[str]:
    """Numeric time directories, sorted by value."""
    names = [p.name for p in case_dir.iterdir() if p.is_dir() and _NUM_TIME.match(p.name)]
    return sorted(names, key=float)


# processor0, processor1, ... or, with the collated file handler, processors4 / processors4_0-1.
PROCESSOR_N = re.compile(r"^processor\d+$")
_PROCESSOR = re.compile(r"^processor(?:(\d+)|s(\d+)(?:_(\d+)-\d+)?)$")


def processor_dirs(case_dir: Path) -> list[Path]:
    found = [(m, p) for p in case_dir.glob("processor*") if (m := _PROCESSOR.match(p.name)) and p.is_dir()]
    return [p for m, p in sorted(found, key=lambda x: (x[0].group(1) is not None, int(x[0].group(1) or x[0].group(3) or 0)))]


def subdomains(procs: list[Path]) -> int:
    """How many MPI ranks a decomposition made of these directories is for."""
    if not procs:
        return 0
    collated = _PROCESSOR.match(procs[0].name).group(2)
    return int(collated) if collated else len(procs)


_COMPONENTS = {"scalar": 1, "vector": 3, "symmTensor": 6, "tensor": 9, "sphericalTensor": 1}
_BIN_LIST = re.compile(rb"List<(\w+)>\s*(\d+)\s*\(")
_BIN_REF = re.compile(r"<BIN(\d+)>")


def _read_bytes(path: Path) -> bytes:
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as f:
            return f.read()
    return path.read_bytes()


def decode(data: bytes) -> tuple[str, list[np.ndarray]]:
    """Text of a field file, with binary list payloads lifted out into arrays.

    In `format binary` files each `List<T> N (` is followed by N*k raw floats and `)`. Those payloads
    are replaced by `<BINi>` placeholders so the rest can be parsed as text.
    """
    head = data[:4000].decode(errors="replace")
    if not re.search(r"format\s+binary", head):
        return data.decode(errors="replace"), []
    arch = re.search(r'arch\s+"([^"]*)"', head)
    arch = arch.group(1) if arch else "LSB;label=32;scalar=64"
    size = int(m.group(1)) // 8 if (m := re.search(r"scalar=(\d+)", arch)) else 8
    dtype = np.dtype(f"{'>' if 'MSB' in arch else '<'}f{size}")
    arrays: list[np.ndarray] = []
    parts: list[bytes] = []
    pos = 0
    for m in _BIN_LIST.finditer(data):
        if m.start() < pos or (k := _COMPONENTS.get(m.group(1).decode())) is None:
            continue
        n, start = int(m.group(2)), m.end()
        end = start + n * k * size
        if data[end : end + 1] != b")":
            continue  # not a binary payload (e.g. an ASCII list)
        arrays.append(np.frombuffer(data, dtype=dtype, count=n * k, offset=start).astype(float).reshape(n, k))
        parts += [data[pos : m.start()], f"List<{m.group(1).decode()}> {n} <BIN{len(arrays) - 1}>".encode()]
        pos = end + 1
    parts.append(data[pos:])
    return b"".join(parts).decode(errors="replace"), arrays


def field_path(case_dir: Path, time: str, field: str, region: str | None = None) -> Path | None:
    base = case_dir / time / region if region else case_dir / time
    for p in (base / field, base / f"{field}.gz"):
        if p.is_file():
            return p
    return None


def _values(text: str, arrays: list[np.ndarray] | None = None) -> np.ndarray | None:
    """Values of `uniform X` / `nonuniform List<T> N (...)` (ASCII or a binary placeholder) as an (N, k) array; None if
    it cannot be evaluated without OpenFOAM (a `$macro`, `#calc`, ...)."""
    try:
        return _parse_values(re.sub(r"\[[^\]]*\]", " ", text[:200]).lstrip() + text[200:], arrays)  # units: `uniform [bar] 1`
    except ValueError:
        return None


def _parse_values(text: str, arrays: list[np.ndarray] | None) -> np.ndarray | None:
    if arrays and (b := _BIN_REF.search(text)):
        return arrays[int(b.group(1))]
    if text.startswith("uniform"):
        body = text[len("uniform") :].strip().strip(";").strip()
        nums = np.array(body.replace("(", " ").replace(")", " ").split(), dtype=float)
        return nums.reshape(1, -1)
    m = re.match(r"nonuniform\s+(?:List<(\w+)>\s*)?(\d+)\s*([({])", text)
    if not m:
        return None
    kind, n = m.group(1), int(m.group(2))
    if n == 0:
        return np.zeros((0, 1))
    k = _COMPONENTS.get(kind)
    if k is None:
        return None
    body = text[m.end() :]
    if m.group(3) == "{":  # `N{value}`: n times the same value
        value = np.array(body[: body.rfind("}")].replace("(", " ").replace(")", " ").split(), dtype=float)
        return np.tile(value, (n, 1)) if value.size == k else None
    body = body[: body.rfind(")")]
    arr = np.array(body.replace("(", " ").replace(")", " ").split(), dtype=float)
    if arr.size != n * k:
        return None
    return arr.reshape(n, k)


def entries(path: Path) -> tuple[np.ndarray | None, dict[str, dict], Callable[[str], np.ndarray | None]]:
    """The internal values of a field (one row if uniform), the entries of its patches as text, and what turns such a text into values."""
    _, _, internal, patches, arrays = _parts(path)

    def read(text: str) -> np.ndarray | None:
        return _values(text, arrays) if isinstance(text, str) else None

    return read(internal), patches, read


def points(path: Path) -> np.ndarray:
    """The points of a mesh, as an (N, 3) array."""
    data = _read_bytes(path)
    m = re.search(rb"^(\d+)\s*\(", data, re.M)
    if not m:
        raise ValueError(f"no list of points in {path.name}")
    if re.search(rb"format\s+binary", data[:2000]):
        size = int(b.group(1)) // 8 if (b := re.search(rb"scalar=(\d+)", data[:2000])) else 8
        return np.frombuffer(data, dtype=f"<f{size}", count=3 * int(m.group(1)), offset=m.end()).reshape(-1, 3)
    return np.array(data[m.end() : data.rfind(b")")].translate(None, b"()").split(), dtype=float).reshape(-1, 3)


def labels(path: Path) -> np.ndarray | None:
    """A list of whole numbers, such as cellProcAddressing."""
    data = _read_bytes(path)
    if not (m := re.search(rb"^(\d+)\s*\(", data, re.M)):
        return None
    if re.search(rb"format\s+binary", data[:2000]):
        size = int(b.group(1)) // 8 if (b := re.search(rb"label=(\d+)", data[:2000])) else 4
        return np.frombuffer(data, dtype=f"<i{size}", count=int(m.group(1)), offset=m.end())
    return np.array(data[m.end() : data.rfind(b")")].split(), dtype=int)


def _r(v: float, digits: int = 6) -> float:
    return float(f"{v:.{digits}g}")


def _mmm(col: np.ndarray) -> list[float]:
    """Six digits, or as many as it takes to show the width of the range: an absolute pressure may vary by a few Pa."""
    lo, hi = float(col.min()), float(col.max())
    width = hi - lo
    digits = math.floor(math.log10(max(abs(lo), abs(hi)))) - math.floor(math.log10(width)) + 3 if 0 < width < math.inf else 6
    return [_r(v, min(max(digits, 6), 12)) for v in (lo, hi, col.mean())]


def _stats(arr: np.ndarray) -> dict:
    """[min, max, mean] per scalar / magnitude / component; a single value for uniform data."""
    if arr.shape[0] == 1:
        vals = [_r(v) for v in arr[0]]
        return {"value": vals[0] if len(vals) == 1 else vals}
    out: dict = {"count": int(arr.shape[0])}
    if arr.shape[1] == 1:
        out["min_max_mean"] = _mmm(arr[:, 0])
    else:
        out["magnitude"] = _mmm(np.linalg.norm(arr, axis=1))
        names = "xyz" if arr.shape[1] == 3 else [str(i) for i in range(arr.shape[1])]
        for i, c in enumerate(names):
            if np.ptp(arr[:, i]) > 0 or abs(arr[0, i]) > 0:
                out[c] = _mmm(arr[:, i])
    return out


def _parts(path: Path) -> tuple[str, str | None, str | None, dict[str, dict], list[np.ndarray]]:
    """Format, dimensions, internal field and patches of a field file, all as text, and the binary lists in them."""
    text, arrays = decode(_read_bytes(path))
    dimensions = re.search(r"^dimensions\s+([^;]+);", text, re.M)
    bf = text.find("\nboundaryField")
    internal, patches = None, {}
    if m := re.search(r"^internalField\s+", text[: bf if bf > 0 else len(text)], re.M):
        # A semicolon ends it, or a brace if it is a dictionary. Binary payloads, which may contain them, are gone by now.
        end = text.rfind("}", m.end(), bf if bf > 0 else len(text)) + 1 if text.startswith("{", m.end()) else text.find(";", m.end())
        internal = text[m.end() : end if end > 0 else len(text)]
    if bf > 0:
        found = dictparse.parse(text[bf:], elide=False).get("boundaryField")
        patches = {name: d for name, d in found.items() if isinstance(d, dict)} if isinstance(found, dict) else {}
    return "binary" if arrays else "ascii", dimensions.group(1).strip() if dimensions else None, internal, patches, arrays


def _load(path: Path) -> dict:
    """Values of a field file: format, dimensions, internal array and per-patch (type, array)."""
    kind, dimensions, internal, patches, arrays = _parts(path)
    out: dict = {"format": kind, "dimensions": dimensions, "internal": None, "raw": None, "patches": {}}
    if internal is not None:
        out["internal"], out["raw"] = _values(internal, arrays), " ".join(internal[:600].split())[:240]
    for name, d in patches.items():
        value = d.get("value")
        arr = _values(value, arrays) if isinstance(value, str) else None
        out["patches"][name] = (d.get("type"), arr, value[:120] if isinstance(value, str) and arr is None else None)
    return out


def _merge(parts: list[tuple[np.ndarray, int | None]]) -> np.ndarray | None:
    """Join the pieces of a decomposed field; a uniform piece (one row) counts for all the cells it stands for."""
    rows = [arr for arr, _ in parts if arr.size]
    if not rows:
        return None
    if all(r.shape[0] == 1 and np.array_equal(r, rows[0]) for r in rows):
        return rows[0]
    return np.concatenate([np.repeat(a, n, axis=0) if a.shape[0] == 1 and n else a for a, n in parts if a.size])


def field_stats(path: Path | list[Path], counts: list[dict] | None = None) -> dict:
    """Statistics of a field file, or of the per-processor pieces of a decomposed one.

    `counts` gives, per piece, the number of cells (key None) and of faces per patch: needed to weigh pieces
    that are uniform.
    """
    paths = path if isinstance(path, list) else [path]
    pieces = [_load(p) for p in paths]
    counts = counts or [{} for _ in pieces]
    first = pieces[0]
    out: dict = {"format": first["format"]}
    if first["dimensions"]:
        out["dimensions"] = first["dimensions"]
    internal = _merge([(p["internal"], c.get(None)) for p, c in zip(pieces, counts, strict=True) if p["internal"] is not None])
    if internal is not None:
        out["internal"] = _stats(internal)
    elif first["raw"] is not None:
        out["internal"] = {"raw": first["raw"]}
    patches: dict = {}
    for piece, count in zip(pieces, counts, strict=True):
        for name, (kind, arr, raw) in piece["patches"].items():
            if len(pieces) > 1 and str(kind).startswith("processor"):
                continue  # the cuts between subdomains, not boundaries of the case
            entry = patches.setdefault(name, (kind, [], raw))
            if arr is not None:
                entry[1].append((arr, count.get(name)))
    if patches:
        out["patches"] = {}
        for name, (kind, parts, raw) in patches.items():
            arr = _merge(parts)
            out["patches"][name] = {"type": kind, **(_stats(arr) if arr is not None else {"raw": raw} if raw else {})}
    return out
