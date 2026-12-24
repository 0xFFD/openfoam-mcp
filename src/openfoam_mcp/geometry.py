"""Inspection of surface geometry (STL/OBJ): size, units, watertightness, projected areas, tunnel suggestions."""

from __future__ import annotations

import gzip
import re
from pathlib import Path

import numpy as np

from .errors import FoamError

_MAX_PROJECTED = 1_000_000  # triangles; beyond this the silhouette takes too long
_MAX_INTERVALS = 3_000_000  # triangle pieces of a silhouette; more would need gigabytes


def _r(v: float) -> float:
    return float(f"{v:.5g}")


def _vec(v) -> list[float]:
    return [_r(x) for x in v]


def load(path: Path) -> tuple[np.ndarray, list[tuple[str, int]]]:
    """Triangles as an (N, 3, 3) array, and the named parts as (name, triangle count) in file order."""
    data = gzip.decompress(path.read_bytes()) if path.suffix.lower() == ".gz" else path.read_bytes()
    kind = Path(path.stem).suffix.lower() if path.suffix.lower() == ".gz" else path.suffix.lower()
    if kind == ".stl":
        tris, parts = _stl(data)
    elif kind == ".obj":
        tris, parts = _obj(data.decode(errors="replace"))
    else:
        raise FoamError(f"Unsupported geometry '{path.name}': use STL or OBJ (optionally .gz).")
    if not len(tris):
        raise FoamError(f"{path.name} contains no triangles.")
    if not np.isfinite(tris).all():
        raise FoamError(f"{path.name} contains non-finite coordinates.")
    return tris, parts


def _stl(data: bytes) -> tuple[np.ndarray, list[tuple[str, int]]]:
    # Binary files may start with "solid" too, so trust the length: 80-byte header, count, 50 bytes per facet.
    if len(data) >= 84:
        n = int.from_bytes(data[80:84], "little")
        if len(data) == 84 + 50 * n:
            facets = np.frombuffer(data, dtype=np.dtype([("f", "<f4", 12), ("attr", "<u2")]), count=n, offset=84)
            return facets["f"][:, 3:].reshape(-1, 3, 3).astype(float), []
    vertices = re.findall(rb"^\s*vertex\s+(\S+)\s+(\S+)\s+(\S+)", data, re.M | re.I)
    if len(vertices) % 3:
        raise FoamError("Truncated or malformed ASCII STL: the number of vertices is not a multiple of three.")
    try:
        tris = np.array(vertices, dtype=float).reshape(-1, 3, 3)
    except ValueError as e:
        raise FoamError(f"Malformed ASCII STL: {e}") from None
    parts = []
    for m in re.finditer(rb"^\s*solid\b[ \t]*([^\r\n]*)(.*?)^\s*endsolid", data, re.M | re.S | re.I):
        parts.append((m.group(1).decode(errors="replace").strip() or "(unnamed)", len(re.findall(rb"^\s*endfacet", m.group(2), re.M | re.I))))
    return tris, parts


def _obj(text: str) -> tuple[np.ndarray, list[tuple[str, int]]]:
    points: list[list[float]] = []
    faces: list[tuple[int, int, int]] = []
    parts: dict[str, int] = {}
    part = "(unnamed)"
    for line in text.splitlines():
        w = line.split()
        if not w:
            continue
        if w[0] == "v":
            points.append([float(x) for x in w[1:4]])
        elif w[0] in ("g", "o") and len(w) > 1:
            part = " ".join(w[1:])
        elif w[0] == "f":
            ids = [int(x.split("/")[0]) for x in w[1:]]
            ids = [i - 1 if i > 0 else len(points) + i for i in ids]
            for a, b in zip(ids[1:-1], ids[2:], strict=True):  # polygons become triangle fans
                faces.append((ids[0], a, b))
                parts[part] = parts.get(part, 0) + 1
    if not faces:
        return np.zeros((0, 3, 3)), []
    return np.array(points)[np.array(faces)], list(parts.items())


def extent(path: Path, scale: float = 1.0) -> list[float]:
    """Length, width and height of the geometry times `scale`."""
    tris, _ = load(path)
    return _vec((tris.max(axis=(0, 1)) - tris.min(axis=(0, 1))) * scale)


def _topology(tris: np.ndarray, size: float) -> dict:
    """Open and shared edges, found by merging vertices that coincide to within a millionth of the size."""
    keys = np.round(tris.reshape(-1, 3) / (size * 1e-6)).astype(np.int64)
    keys -= keys.min(axis=0)  # now 0 to a million: three fit into one integer, which sorts ten times faster than rows
    _, ids = np.unique(keys @ np.array([1 << 42, 1 << 21, 1]), return_inverse=True)
    ids = ids.reshape(-1, 3)
    good = (ids[:, 0] != ids[:, 1]) & (ids[:, 1] != ids[:, 2]) & (ids[:, 0] != ids[:, 2])
    directed = np.concatenate([ids[good][:, [0, 1]], ids[good][:, [1, 2]], ids[good][:, [2, 0]]])
    pair = np.array([len(ids) * 3, 1])
    _, uses = np.unique(np.sort(directed, axis=1) @ pair, return_counts=True)
    _, same_way = np.unique(directed @ pair, return_counts=True)
    out = {
        "degenerate_triangles": int((~good).sum()),
        "open_edges": int((uses == 1).sum()),
        "edges_shared_by_more_than_two": int((uses > 2).sum()),
    }
    out["watertight"] = out["open_edges"] == 0
    # In a consistently oriented surface neighbouring triangles run along their common edge in opposite directions.
    out["consistent_normals"] = bool((same_way == 1).all())
    return out


def _projected_area(tris: np.ndarray, axis: int, rows: int = 1000) -> float:
    """Area of the silhouette seen along `axis` (the reference area of drag and lift coefficients).

    Measured in rows: in the middle of a row each triangle covers an interval, and the length of their union is exact
    however thin the body is. Counting the pixels of a drawing is not, as outlines are painted a pixel wide.
    """
    flat = np.delete(tris, axis, axis=2)
    lo = flat.min(axis=(0, 1))
    size = flat.max(axis=(0, 1)) - lo
    if not size.all():
        return 0.0
    flat = (flat - lo) / size
    heights = np.ptp(flat, axis=1).sum(axis=0)
    if heights[0] < heights[1]:  # the fewer rows a triangle spans, the less work
        flat = flat[:, :, ::-1]
    rows = max(1, int(min(rows, _MAX_INTERVALS / heights.min())))
    flat = flat * [1, rows]
    a, b, c = np.moveaxis(np.take_along_axis(flat, flat[:, :, 1:].argsort(axis=1), axis=1), 1, 0)  # corners from low to high
    first = np.ceil(a[:, 1] - 0.5).astype(int)
    n = np.ceil(c[:, 1] - 0.5).astype(int) - first
    t = np.repeat(np.arange(len(n)), n)
    row = first[t] + np.arange(len(t)) - np.repeat(np.cumsum(n) - n, n)
    y = row + 0.5
    a, b, c = a[t], b[t], c[t]

    def crossing(p, q):
        return p[:, 0] + (q[:, 0] - p[:, 0]) * (y - p[:, 1]) / (q[:, 1] - p[:, 1])

    below = (y < b[:, 1])[:, None]
    ends = np.sort([crossing(a, c), crossing(np.where(below, a, b), np.where(below, b, c))], axis=0) + 2.0 * row  # rows end to end
    start, end = ends[:, ends[0].argsort()]
    done = np.append(-1.0, np.maximum.accumulate(end)[:-1])
    return float((end - np.maximum(start, done)).clip(0).sum() / rows * size.prod())


def inspect(path: Path, flow_axis: str | None = None) -> dict:
    """Everything an agent needs to know before meshing around (or inside) this surface."""
    tris, parts = load(path)
    lo, hi = tris.min(axis=(0, 1)), tris.max(axis=(0, 1))
    size = hi - lo
    big = float(size.max())
    if big <= 0:
        raise FoamError("The geometry has no extent.")
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    out: dict = {
        "triangles": len(tris),
        "bounds": {"min": _vec(lo), "max": _vec(hi)},
        "size": _vec(size),
        "surface_area": _r(np.linalg.norm(cross, axis=1).sum() / 2),
        **_topology(tris, big),
    }
    centre = (lo + hi) / 2  # keeps the sum of signed tetrahedra accurate far from the origin
    volume = float(np.einsum("ij,ij->i", tris[:, 0] - centre, cross).sum() / 6)
    notes = []
    if out["watertight"] and out["consistent_normals"]:
        out["volume"] = _r(abs(volume))
        out["normals"] = "outward" if volume > 0 else "inward"
        if volume < 0:
            notes.append("Normals point inward: harmless for snappyHexMesh, but reverse them for tools that need outward normals.")
    else:
        if not out["watertight"]:
            notes.append(
                f"{out['open_edges']} open edges: the surface is not closed. snappyHexMesh may leak through gaps larger than the local "
                "cell size; find them with surfaceCheck and repair the CAD if the mesh fills the wrong side."
            )
        if not out["consistent_normals"]:
            notes.append("Triangle orientation is inconsistent; surfaceOrient can repair it.")
    if len(tris) <= _MAX_PROJECTED:
        out["projected_area"] = {a: _r(_projected_area(tris, i)) for i, a in enumerate("xyz")}
    else:
        notes.append(f"projected_area is only computed for up to {_MAX_PROJECTED:,} triangles: use a coarser export to get it.")
    if parts and (len(parts) > 1 or parts[0][0] != "(unnamed)"):
        listed = [{"name": n, "triangles": c} for n, c in parts[:40]]
        out["parts"] = listed if len(parts) <= 40 else [*listed, f"... {len(parts) - 40} more"]
    if big > 50:
        notes.append(
            f"The largest dimension is {big:.4g}. OpenFOAM works in metres: if this was exported in millimetres, scale it by 0.001 "
            "(run surfaceTransformPoints) before meshing."
        )
    elif big < 1e-3:
        notes.append(f"The largest dimension is only {big:.3g} m; check the units of the export.")
    if flow_axis:
        out["wind_tunnel"] = _tunnel(lo, hi, flow_axis)
    if notes:
        out["notes"] = notes
    return out


def _tunnel(lo: np.ndarray, hi: np.ndarray, flow_axis: str) -> dict:
    """A conventional external-aerodynamics domain: 5 lengths upstream and around, 10 downstream."""
    m = re.fullmatch(r"([+-]?)([xyz])", flow_axis.strip().lower())
    if not m:
        raise FoamError("flow_axis must be x, y or z, optionally with a sign (e.g. '-x').")
    axis = "xyz".index(m.group(2))
    size = hi - lo
    big = float(size.max())
    d_lo, d_hi = lo - 5 * big, hi + 5 * big
    if m.group(1) == "-":
        d_lo[axis] = lo[axis] - 10 * big
    else:
        d_hi[axis] = hi[axis] + 10 * big
    cell = big / 4
    # An odd fraction of a cell, so that the point is unlikely to fall on a cell face.
    inside = hi + 2.0 * big + cell * 0.3137
    return {
        "domain": {"min": _vec(d_lo), "max": _vec(d_hi)},
        "background_cell": _r(cell),
        "background_cells": [int(np.ceil(v / cell)) for v in d_hi - d_lo],
        "surface_level_for_64_cells_across": 4,
        "locationInMesh": _vec(inside),
        "note": "5 body lengths upstream, above and to the sides, 10 downstream (blockage well under 1 %). For a body on the ground, "
        "raise the lower bound to the floor.",
    }
